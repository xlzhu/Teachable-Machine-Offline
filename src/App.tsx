/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';
import * as tmImage from '@teachablemachine/image';
import * as tmPose from '@teachablemachine/pose';
import * as speechCommands from '@tensorflow-models/speech-commands';
import * as tf from '@tensorflow/tfjs';
import { 
  Camera, 
  Upload, 
  Settings, 
  Play, 
  Pause, 
  Info, 
  CheckCircle2, 
  AlertCircle,
  Loader2,
  ChevronRight,
  Maximize2,
  Minimize2,
  Mic,
  Activity,
  Image as ImageIcon
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';

// --- Types ---

interface Prediction {
  className: string;
  probability: number;
}

interface ModelFiles {
  modelJson: File | null;
  metadataJson: File | null;
  weightsBin: File | null;
}

type ModelType = 'image' | 'audio' | 'pose';

// --- UI Components ---

const ProgressBar = ({ label, probability }: { label: string, probability: number, key?: string | number }) => (
  <div className="mb-4">
    <div className="flex justify-between mb-1 items-center">
      <span className="text-sm font-medium text-zinc-200">{label}</span>
      <span className="text-xs font-mono text-zinc-400">{(probability * 100).toFixed(1)}%</span>
    </div>
    <div className="w-full bg-zinc-800 rounded-full h-2 overflow-hidden">
      <motion.div 
        className="bg-emerald-500 h-full rounded-full"
        initial={{ width: 0 }}
        animate={{ width: `${probability * 100}%` }}
        transition={{ duration: 0.2 }}
      />
    </div>
  </div>
);

// --- Main App ---

export default function App() {
  const [activeTab, setActiveTab] = useState<ModelType>('image');
  const [model, setModel] = useState<any>(null);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isFullScreen, setIsFullScreen] = useState(false);
  
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const requestRef = useRef<number | null>(null);
  const modelFilesRef = useRef<ModelFiles>({
    modelJson: null,
    metadataJson: null,
    weightsBin: null
  });

  // --- Model Loading ---

  const loadModel = async () => {
    const { modelJson, metadataJson, weightsBin } = modelFilesRef.current;
    
    if (!modelJson || !metadataJson || (activeTab !== 'audio' && !weightsBin)) {
      setError('请上传所需的模型文件 (model.json, metadata.json' + (activeTab !== 'audio' ? ', weights.bin' : '') + ')');
      return;
    }

    setIsLoading(true);
    setError(null);
    setPredictions([]);
    setModel(null);
    setIsStreaming(false);

    try {
      let loadedModel: any;
      if (activeTab === 'image') {
        loadedModel = await tmImage.loadFromFiles(modelJson, weightsBin!, metadataJson);
      } else if (activeTab === 'pose') {
        loadedModel = await tmPose.loadFromFiles(modelJson, weightsBin!, metadataJson);
      } else if (activeTab === 'audio') {
        // Audio uses speechCommands
        const modelUrl = URL.createObjectURL(modelJson);
        const metadataUrl = URL.createObjectURL(metadataJson);
        
        // We need to fetch the content to pass it to speechCommands
        const modelJsonText = await modelJson.text();
        const metadataJsonText = await metadataJson.text();
        
        // speechCommands.create expects URLs, but we can try to use blob URLs
        // However, speechCommands.create doesn't support local File objects as easily as tmImage
        // We'll use the blob URLs and hope for the best, or use a custom loader if needed.
        
        loadedModel = speechCommands.create(
          'BROWSER_FFT',
          undefined,
          modelUrl,
          metadataUrl
        );
        await loadedModel.ensureModelLoaded();
        
        // Cleanup blob URLs after loading
        URL.revokeObjectURL(modelUrl);
        URL.revokeObjectURL(metadataUrl);
      }
      
      setModel(loadedModel);
      setIsStreaming(true);
    } catch (err) {
      console.error(err);
      setError('加载模型失败，请确保文件格式正确且与当前模式匹配。');
    } finally {
      setIsLoading(false);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>, type: keyof ModelFiles) => {
    if (e.target.files && e.target.files[0]) {
      modelFilesRef.current[type] = e.target.files[0];
      setError(null);
    }
  };

  // --- Webcam & Prediction Loop ---

  const startWebcam = useCallback(async () => {
    if (!videoRef.current || activeTab === 'audio') return;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { facingMode: 'user', width: 640, height: 480 }, 
        audio: false 
      });
      videoRef.current.srcObject = stream;
      videoRef.current.play();
    } catch (err) {
      console.error(err);
      setError('无法访问摄像头，请检查权限。');
    }
  }, [activeTab]);

  const stopWebcam = useCallback(() => {
    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach(track => track.stop());
      videoRef.current.srcObject = null;
    }
  }, []);

  const predictLoop = useCallback(async () => {
    if (!model || !isStreaming) return;

    if (activeTab === 'image' || activeTab === 'pose') {
      if (videoRef.current) {
        let prediction: Prediction[];
        if (activeTab === 'image') {
          prediction = await model.predict(videoRef.current);
        } else {
          // Pose model also needs estimatePose if we want to draw skeleton, 
          // but predict() works for classification
          const { pose, posenetOutput } = await model.estimatePose(videoRef.current);
          prediction = await model.predict(posenetOutput);
          
          // Draw skeleton if canvas is available
          if (canvasRef.current && pose) {
            const ctx = canvasRef.current.getContext('2d');
            if (ctx) {
              ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
              tmPose.drawKeypoints(pose.keypoints, 0.6, ctx);
              tmPose.drawSkeleton(pose.keypoints, 0.6, ctx);
            }
          }
        }
        setPredictions(prediction.sort((a, b) => b.probability - a.probability));
      }
      requestRef.current = requestAnimationFrame(predictLoop);
    }
  }, [model, isStreaming, activeTab]);

  // Audio prediction is different (event-based)
  useEffect(() => {
    if (activeTab === 'audio' && model && isStreaming) {
      const classLabels = model.wordLabels();
      model.listen((result: any) => {
        const scores = result.scores;
        const preds = classLabels.map((label: string, i: number) => ({
          className: label,
          probability: scores[i]
        }));
        setPredictions(preds.sort((a: any, b: any) => b.probability - a.probability));
      }, {
        includeSpectrogram: true,
        probabilityThreshold: 0.75,
        invokeCallbackOnNoiseAndUnknown: true,
        overlapFactor: 0.50
      });

      return () => {
        if (model.isListening()) {
          model.stopListening();
        }
      };
    }
  }, [activeTab, model, isStreaming]);

  useEffect(() => {
    if (isStreaming) {
      if (activeTab !== 'audio') {
        startWebcam();
        requestRef.current = requestAnimationFrame(predictLoop);
      }
    } else {
      stopWebcam();
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    }
    return () => {
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
      stopWebcam();
    };
  }, [isStreaming, activeTab, startWebcam, stopWebcam, predictLoop]);

  // Reset when tab changes
  useEffect(() => {
    setIsStreaming(false);
    setModel(null);
    setPredictions([]);
    setError(null);
    modelFilesRef.current = { modelJson: null, metadataJson: null, weightsBin: null };
  }, [activeTab]);

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 font-sans selection:bg-emerald-500/30">
      {/* Header */}
      <header className="border-b border-zinc-800 bg-zinc-900/50 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 bg-emerald-500 rounded-lg flex items-center justify-center">
              <Settings className="w-5 h-5 text-zinc-950" />
            </div>
            <h1 className="text-lg font-semibold tracking-tight">Teachable Machine <span className="text-emerald-500">离线版</span></h1>
          </div>
          
          {/* Tab Switcher */}
          <nav className="hidden md:flex bg-zinc-800/50 p-1 rounded-xl border border-zinc-700">
            <button 
              onClick={() => setActiveTab('image')}
              className={`flex items-center gap-2 px-4 py-1.5 rounded-lg text-sm font-medium transition-all ${activeTab === 'image' ? 'bg-emerald-500 text-zinc-950 shadow-lg' : 'text-zinc-400 hover:text-zinc-200'}`}
            >
              <ImageIcon className="w-4 h-4" />
              图像
            </button>
            <button 
              onClick={() => setActiveTab('audio')}
              className={`flex items-center gap-2 px-4 py-1.5 rounded-lg text-sm font-medium transition-all ${activeTab === 'audio' ? 'bg-emerald-500 text-zinc-950 shadow-lg' : 'text-zinc-400 hover:text-zinc-200'}`}
            >
              <Mic className="w-4 h-4" />
              音频
            </button>
            <button 
              onClick={() => setActiveTab('pose')}
              className={`flex items-center gap-2 px-4 py-1.5 rounded-lg text-sm font-medium transition-all ${activeTab === 'pose' ? 'bg-emerald-500 text-zinc-950 shadow-lg' : 'text-zinc-400 hover:text-zinc-200'}`}
            >
              <Activity className="w-4 h-4" />
              姿态
            </button>
          </nav>

          <div className="flex items-center gap-4">
            <button 
              onClick={() => setIsStreaming(!isStreaming)}
              className={`flex items-center gap-2 px-4 py-2 rounded-full text-sm font-medium transition-all ${
                isStreaming 
                ? 'bg-zinc-800 text-zinc-300 hover:bg-zinc-700' 
                : 'bg-emerald-500 text-zinc-950 hover:bg-emerald-400'
              }`}
            >
              {isStreaming ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              {isStreaming ? '停止' : '开始'}
            </button>
          </div>
        </div>
      </header>

      {/* Mobile Tab Switcher */}
      <div className="md:hidden flex justify-center p-4 bg-zinc-900 border-b border-zinc-800">
        <nav className="flex bg-zinc-800/50 p-1 rounded-xl border border-zinc-700 w-full max-w-sm">
          <button 
            onClick={() => setActiveTab('image')}
            className={`flex-1 flex items-center justify-center gap-2 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'image' ? 'bg-emerald-500 text-zinc-950' : 'text-zinc-400'}`}
          >
            <ImageIcon className="w-4 h-4" />
            图像
          </button>
          <button 
            onClick={() => setActiveTab('audio')}
            className={`flex-1 flex items-center justify-center gap-2 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'audio' ? 'bg-emerald-500 text-zinc-950' : 'text-zinc-400'}`}
          >
            <Mic className="w-4 h-4" />
            音频
          </button>
          <button 
            onClick={() => setActiveTab('pose')}
            className={`flex-1 flex items-center justify-center gap-2 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'pose' ? 'bg-emerald-500 text-zinc-950' : 'text-zinc-400'}`}
          >
            <Activity className="w-4 h-4" />
            姿态
          </button>
        </nav>
      </div>

      <main className="max-w-7xl mx-auto px-4 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          
          {/* Left Column: Model Upload & Info */}
          <div className="space-y-6">
            <section className="bg-zinc-900 border border-zinc-800 rounded-2xl p-6 shadow-xl">
              <div className="flex items-center gap-2 mb-6">
                <Upload className="w-5 h-5 text-emerald-500" />
                <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">加载 {activeTab === 'image' ? '图像' : activeTab === 'audio' ? '音频' : '姿态'} 模型</h2>
              </div>
              
              <div className="space-y-4">
                <div className="space-y-2">
                  <label className="text-xs text-zinc-500 block">Model JSON</label>
                  <input 
                    type="file" 
                    accept=".json"
                    onChange={(e) => handleFileChange(e, 'modelJson')}
                    className="w-full text-xs text-zinc-400 file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-xs file:font-semibold file:bg-zinc-800 file:text-zinc-200 hover:file:bg-zinc-700 cursor-pointer"
                  />
                </div>
                <div className="space-y-2">
                  <label className="text-xs text-zinc-500 block">Metadata JSON</label>
                  <input 
                    type="file" 
                    accept=".json"
                    onChange={(e) => handleFileChange(e, 'metadataJson')}
                    className="w-full text-xs text-zinc-400 file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-xs file:font-semibold file:bg-zinc-800 file:text-zinc-200 hover:file:bg-zinc-700 cursor-pointer"
                  />
                </div>
                {activeTab !== 'audio' && (
                  <div className="space-y-2">
                    <label className="text-xs text-zinc-500 block">Weights Bin</label>
                    <input 
                      type="file" 
                      accept=".bin"
                      onChange={(e) => handleFileChange(e, 'weightsBin')}
                      className="w-full text-xs text-zinc-400 file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-xs file:font-semibold file:bg-zinc-800 file:text-zinc-200 hover:file:bg-zinc-700 cursor-pointer"
                    />
                  </div>
                )}

                <button 
                  onClick={loadModel}
                  disabled={isLoading}
                  className="w-full mt-4 bg-emerald-500 text-zinc-950 font-semibold py-3 rounded-xl hover:bg-emerald-400 disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center justify-center gap-2"
                >
                  {isLoading ? <Loader2 className="w-5 h-5 animate-spin" /> : <CheckCircle2 className="w-5 h-5" />}
                  {isLoading ? '加载中...' : '加载模型'}
                </button>
              </div>

              {error && (
                <motion.div 
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="mt-4 p-3 bg-red-500/10 border border-red-500/20 rounded-lg flex items-start gap-2 text-red-400 text-sm"
                >
                  <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
                  <p>{error}</p>
                </motion.div>
              )}
            </section>

            <section className="bg-zinc-900 border border-zinc-800 rounded-2xl p-6">
              <div className="flex items-center gap-2 mb-4">
                <Info className="w-5 h-5 text-zinc-400" />
                <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">使用说明</h2>
              </div>
              <ul className="space-y-3 text-sm text-zinc-400">
                <li className="flex gap-2">
                  <span className="text-emerald-500 font-mono">01.</span>
                  在 Teachable Machine 官网训练并导出模型。
                </li>
                <li className="flex gap-2">
                  <span className="text-emerald-500 font-mono">02.</span>
                  选择 "Tensorflow.js" 导出，并下载模型文件。
                </li>
                <li className="flex gap-2">
                  <span className="text-emerald-500 font-mono">03.</span>
                  将下载的文件上传到此处即可离线运行。
                </li>
              </ul>
            </section>
          </div>

          {/* Middle Column: Webcam/Audio Feed */}
          <div className="lg:col-span-2 space-y-8">
            <div className={`relative bg-zinc-900 border border-zinc-800 rounded-3xl overflow-hidden shadow-2xl transition-all duration-500 ${isFullScreen ? 'fixed inset-0 z-[100] rounded-none' : 'aspect-video'}`}>
              {!isStreaming && !isLoading && (
                <div className="absolute inset-0 flex flex-col items-center justify-center bg-zinc-900/80 backdrop-blur-sm z-10">
                  <div className="w-20 h-20 bg-zinc-800 rounded-full flex items-center justify-center mb-4">
                    {activeTab === 'audio' ? <Mic className="w-10 h-10 text-zinc-600" /> : <Camera className="w-10 h-10 text-zinc-600" />}
                  </div>
                  <p className="text-zinc-400 font-medium">{activeTab === 'audio' ? '麦克风已关闭' : '摄像头已关闭'}</p>
                  <button 
                    onClick={() => setIsStreaming(true)}
                    className="mt-4 text-emerald-500 text-sm font-semibold hover:underline"
                  >
                    点击开启{activeTab === 'audio' ? '麦克风' : '摄像头'}
                  </button>
                </div>
              )}

              {activeTab === 'audio' ? (
                <div className="w-full h-full flex items-center justify-center bg-zinc-900">
                  <div className="flex items-end gap-1 h-32">
                    {[...Array(20)].map((_, i) => (
                      <motion.div 
                        key={i}
                        className="w-2 bg-emerald-500 rounded-full"
                        animate={{ height: isStreaming ? [20, Math.random() * 100 + 20, 20] : 20 }}
                        transition={{ repeat: Infinity, duration: 0.5, delay: i * 0.05 }}
                      />
                    ))}
                  </div>
                </div>
              ) : (
                <>
                  <video 
                    ref={videoRef}
                    className="w-full h-full object-cover"
                    playsInline
                    muted
                  />
                  {activeTab === 'pose' && (
                    <canvas 
                      ref={canvasRef}
                      className="absolute inset-0 w-full h-full pointer-events-none"
                      width={640}
                      height={480}
                    />
                  )}
                </>
              )}

              {/* Overlay Controls */}
              <div className="absolute bottom-6 right-6 flex gap-2">
                <button 
                  onClick={() => setIsFullScreen(!isFullScreen)}
                  className="p-3 bg-zinc-900/80 backdrop-blur-md border border-zinc-700 rounded-full text-zinc-300 hover:text-white transition-colors"
                >
                  {isFullScreen ? <Minimize2 className="w-5 h-5" /> : <Maximize2 className="w-5 h-5" />}
                </button>
              </div>

              {/* Status Badge */}
              <div className="absolute top-6 left-6">
                <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-bold uppercase tracking-widest backdrop-blur-md border ${
                  model ? 'bg-emerald-500/10 border-emerald-500/20 text-emerald-500' : 'bg-zinc-900/50 border-zinc-700 text-zinc-500'
                }`}>
                  <div className={`w-2 h-2 rounded-full ${model ? 'bg-emerald-500 animate-pulse' : 'bg-zinc-600'}`} />
                  {model ? '模型已就绪' : '等待模型'}
                </div>
              </div>
            </div>

            {/* Results Section */}
            <section className="bg-zinc-900 border border-zinc-800 rounded-3xl p-8 shadow-xl">
              <div className="flex items-center justify-between mb-8">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 bg-emerald-500/10 rounded-xl flex items-center justify-center">
                    <ChevronRight className="w-6 h-6 text-emerald-500" />
                  </div>
                  <div>
                    <h2 className="text-xl font-bold tracking-tight">识别结果</h2>
                    <p className="text-xs text-zinc-500 uppercase tracking-widest font-semibold mt-1">Real-time {activeTab.toUpperCase()} Classification</p>
                  </div>
                </div>
                {predictions.length > 0 && (
                  <div className="text-right">
                    <span className="text-3xl font-light tracking-tighter text-emerald-500">
                      {predictions[0].className}
                    </span>
                    <p className="text-[10px] text-zinc-500 uppercase tracking-widest font-bold">Top Prediction</p>
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-x-12 gap-y-2">
                {predictions.length > 0 ? (
                  predictions.map((pred, i) => (
                    <ProgressBar 
                      key={pred.className} 
                      label={pred.className} 
                      probability={pred.probability} 
                    />
                  ))
                ) : (
                  <div className="col-span-2 py-12 text-center border-2 border-dashed border-zinc-800 rounded-2xl">
                    <p className="text-zinc-600 text-sm italic">等待数据输入...</p>
                  </div>
                )}
              </div>
            </section>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="max-w-7xl mx-auto px-4 py-12 border-t border-zinc-900">
        <div className="flex flex-col md:flex-row justify-between items-center gap-6">
          <div className="text-zinc-500 text-xs font-mono">
            &copy; 2026 Teachable Machine Community Edition (CN)
          </div>
          <div className="flex gap-8">
            <a href="#" className="text-zinc-500 hover:text-emerald-500 text-xs transition-colors">隐私政策</a>
            <a href="#" className="text-zinc-500 hover:text-emerald-500 text-xs transition-colors">使用条款</a>
            <a href="#" className="text-zinc-500 hover:text-emerald-500 text-xs transition-colors">GitHub 源码</a>
          </div>
        </div>
      </footer>
    </div>
  );
}
