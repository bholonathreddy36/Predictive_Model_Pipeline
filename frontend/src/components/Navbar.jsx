import React from 'react';
import { Upload, Table, Cpu, BarChart3, Binary, Sparkles } from 'lucide-react';

const navItems = [
  { id: 'upload', label: 'Upload Dataset', icon: Upload },
  { id: 'preview', label: 'Dataset Preview', icon: Table },
  { id: 'train', label: 'Train Models', icon: Cpu },
  { id: 'evaluation', label: 'Evaluation Dashboard', icon: BarChart3 },
  { id: 'prediction', label: 'Prediction Page', icon: Binary },
];

export default function Navbar({ activeTab, setActiveTab }) {
  return (
    <header className="sticky top-0 z-50 bg-slate-950/80 backdrop-blur-md border-b border-slate-800/80">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo Brand */}
          <div className="flex items-center space-x-3 cursor-pointer" onClick={() => setActiveTab('upload')}>
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 p-0.5 glow-blue flex items-center justify-center">
              <div className="w-full h-full bg-slate-950 rounded-[10px] flex items-center justify-center">
                <Sparkles className="w-5 h-5 text-blue-400 animate-pulse" />
              </div>
            </div>
            <div>
              <h1 className="font-bold text-lg text-white tracking-tight leading-tight">
                Predictive<span className="text-blue-500">Pipeline</span>
              </h1>
              <p className="text-xs text-slate-400 font-medium">FastAPI & Scikit-Learn Engine</p>
            </div>
          </div>

          {/* Navigation Links */}
          <nav className="flex items-center space-x-1 sm:space-x-2">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-sm font-medium transition-all duration-200 ${
                    isActive
                      ? 'bg-blue-600/20 text-blue-400 border border-blue-500/30 shadow-lg shadow-blue-500/10'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/60 border border-transparent'
                  }`}
                >
                  <Icon className={`w-4 h-4 ${isActive ? 'text-blue-400' : 'text-slate-400'}`} />
                  <span className="hidden md:inline">{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </div>
    </header>
  );
}
