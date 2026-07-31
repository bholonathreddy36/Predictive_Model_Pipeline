import React, { useState, useEffect } from 'react';
import { BarChart3, Trophy, CheckCircle, AlertCircle, RefreshCw, Layers } from 'lucide-react';
import { getEvaluationDashboard } from '../api';

export default function EvaluationDashboardPage() {
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchDashboard = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getEvaluationDashboard();
      setReport(data);
    } catch (err) {
      setError(err.response?.data?.detail || 'No evaluation report found. Run model training first.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDashboard();
  }, []);

  if (loading) {
    return (
      <div className="py-20 text-center text-slate-400">
        <div className="w-10 h-10 border-4 border-blue-500 border-t-transparent rounded-full animate-spin mx-auto mb-4"></div>
        <p>Loading Evaluation Metrics...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-xl mx-auto py-16 px-4 text-center">
        <div className="p-6 rounded-2xl glass-card border-amber-500/30 bg-amber-500/10 text-amber-300">
          <AlertCircle className="w-10 h-10 mx-auto mb-3 text-amber-400" />
          <h3 className="text-lg font-bold">No Evaluation Results</h3>
          <p className="text-sm mt-1 text-slate-400">{error}</p>
        </div>
      </div>
    );
  }

  const leaderboard = report?.leaderboard || {};
  const bestModelName = report?.best_model_name;

  return (
    <div className="max-w-7xl mx-auto py-8 px-4 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-white tracking-tight">Model Evaluation Dashboard</h2>
          <p className="text-slate-400 text-sm mt-1">Comparative performance evaluation metrics across trained candidate models.</p>
        </div>
        <button
          onClick={fetchDashboard}
          className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-700 text-sm font-medium self-start"
        >
          <RefreshCw className="w-4 h-4" />
          <span>Refresh Metrics</span>
        </button>
      </div>

      {/* Champion Model Banner */}
      <div className="glass-card rounded-2xl p-6 border border-emerald-500/40 bg-gradient-to-r from-slate-900 to-emerald-950/30 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
        <div className="flex items-center space-x-4">
          <div className="w-14 h-14 rounded-2xl bg-amber-500/20 text-amber-400 flex items-center justify-center border border-amber-500/30">
            <Trophy className="w-8 h-8" />
          </div>
          <div>
            <span className="text-xs uppercase font-semibold text-emerald-400 tracking-wider">Champion Selected Model</span>
            <h3 className="text-3xl font-extrabold text-white mt-1">{bestModelName}</h3>
            <p className="text-xs text-slate-400 mt-1">Ranked by {report?.primary_metric} = {report?.best_score}</p>
          </div>
        </div>

        <div className="flex items-center space-x-3 bg-slate-900/80 px-5 py-3 rounded-xl border border-slate-800">
          <CheckCircle className="w-5 h-5 text-emerald-400" />
          <span className="text-sm font-medium text-slate-200">Artifact: <code className="text-blue-400">models/trained/best_model.pkl</code></span>
        </div>
      </div>

      {/* Model Performance Comparison Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {Object.entries(leaderboard).map(([modelName, metrics]) => {
          const isWinner = modelName === bestModelName;
          return (
            <div
              key={modelName}
              className={`glass-card rounded-2xl p-6 border transition-all ${
                isWinner ? 'border-emerald-500/50 bg-emerald-500/5 glow-blue' : 'border-slate-800'
              }`}
            >
              <div className="flex items-center justify-between mb-4">
                <span className="text-sm font-bold text-white truncate">{modelName}</span>
                {isWinner && <span className="px-2 py-0.5 rounded text-[10px] uppercase font-bold bg-amber-500/20 text-amber-400 border border-amber-500/30">Winner</span>}
              </div>

              <div className="space-y-3 text-xs">
                {Object.entries(metrics).map(([mName, val]) => (
                  <div key={mName} className="flex justify-between items-center py-1 border-b border-slate-800/60">
                    <span className="text-slate-400 uppercase font-mono">{mName}</span>
                    <span className={`font-mono font-bold ${isWinner ? 'text-emerald-400' : 'text-slate-200'}`}>
                      {val !== null ? val : 'N/A'}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </div>

      {/* Full Metric Leaderboard Table */}
      <div className="glass-card rounded-2xl p-6 border border-slate-800">
        <h3 className="text-lg font-bold text-white mb-4 flex items-center space-x-2">
          <Layers className="w-5 h-5 text-blue-400" />
          <span>Complete Evaluation Leaderboard</span>
        </h3>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm text-slate-300">
            <thead>
              <tr className="bg-slate-900 text-xs uppercase text-slate-400 border-b border-slate-800">
                <th className="p-3">Model</th>
                <th className="p-3">Accuracy / R²</th>
                <th className="p-3">Precision / MAE</th>
                <th className="p-3">Recall / RMSE</th>
                <th className="p-3">F1 Score</th>
                <th className="p-3">ROC AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {Object.entries(leaderboard).map(([name, m]) => (
                <tr key={name} className={name === bestModelName ? 'bg-blue-600/10 font-bold text-white' : ''}>
                  <td className="p-3 font-semibold text-slate-100">{name}</td>
                  <td className="p-3 font-mono">{m.accuracy ?? m.r2_score ?? 'N/A'}</td>
                  <td className="p-3 font-mono">{m.precision ?? m.mae ?? 'N/A'}</td>
                  <td className="p-3 font-mono">{m.recall ?? m.rmse ?? 'N/A'}</td>
                  <td className="p-3 font-mono text-blue-400">{m.f1_score ?? 'N/A'}</td>
                  <td className="p-3 font-mono text-emerald-400">{m.roc_auc ?? 'N/A'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
