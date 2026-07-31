import React, { useState, useEffect } from 'react';
import { Cpu, CheckCircle2, AlertCircle, Trophy, Sparkles } from 'lucide-react';
import { getDatasetSummary, trainModels } from '../api';

export default function TrainModelsPage({ onTrainingSuccess }) {
  const [columns, setColumns] = useState([]);
  const [targetColumn, setTargetColumn] = useState('');
  const [taskType, setTaskType] = useState('classification');
  const [primaryMetric, setPrimaryMetric] = useState('f1_score');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [results, setResults] = useState(null);

  useEffect(() => {
    const fetchColumns = async () => {
      try {
        const summary = await getDatasetSummary();
        if (summary.columns && summary.columns.length > 0) {
          setColumns(summary.columns);
          // Set last column as default target
          setTargetColumn(summary.columns[summary.columns.length - 1]);
        }
      } catch (err) {
        setError('Please upload a dataset first before training models.');
      }
    };
    fetchColumns();
  }, []);

  const handleTaskTypeChange = (e) => {
    const selectedTask = e.target.value;
    setTaskType(selectedTask);
    setPrimaryMetric(selectedTask === 'classification' ? 'f1_score' : 'r2_score');
  };

  const handleTrain = async () => {
    if (!targetColumn) {
      setError('Please select a target column to predict.');
      return;
    }

    setLoading(true);
    setError(null);
    setResults(null);

    try {
      const trainRes = await trainModels({
        target_column: targetColumn,
        task_type: taskType,
        primary_metric: primaryMetric,
        test_size: 0.2
      });
      setResults(trainRes);
      if (onTrainingSuccess) onTrainingSuccess(trainRes);
    } catch (err) {
      setError(err.response?.data?.detail || 'Model training failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto py-8 px-4 space-y-8">
      <div className="text-center max-w-2xl mx-auto">
        <h2 className="text-3xl font-bold text-white tracking-tight">Train Machine Learning Models</h2>
        <p className="text-slate-400 text-sm mt-2">
          Train Linear Regression, Logistic Regression, Decision Tree, Random Forest, and XGBoost models simultaneously.
        </p>
      </div>

      {/* Training Config Panel */}
      <div className="glass-card rounded-2xl p-8 border border-slate-800 space-y-6">
        <div className="flex items-center space-x-3 text-blue-400 font-bold text-lg pb-4 border-b border-slate-800">
          <Cpu className="w-6 h-6" />
          <span>Training Pipeline Configuration</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {/* Target Column Selection */}
          <div>
            <label className="text-xs font-semibold uppercase text-slate-400 block mb-2">Target Variable (y)</label>
            <select
              value={targetColumn}
              onChange={(e) => setTargetColumn(e.target.value)}
              className="w-full bg-slate-900 text-white rounded-xl p-3 border border-slate-700 outline-none focus:border-blue-500 font-medium"
            >
              {columns.map((col) => (
                <option key={col} value={col}>
                  {col}
                </option>
              ))}
            </select>
          </div>

          {/* Task Type */}
          <div>
            <label className="text-xs font-semibold uppercase text-slate-400 block mb-2">Task Type</label>
            <select
              value={taskType}
              onChange={handleTaskTypeChange}
              className="w-full bg-slate-900 text-white rounded-xl p-3 border border-slate-700 outline-none focus:border-blue-500 font-medium"
            >
              <option value="classification">Classification (Categories / Churn / Binary)</option>
              <option value="regression">Regression (Continuous Numerical Prices / Values)</option>
            </select>
          </div>

          {/* Primary Metric */}
          <div>
            <label className="text-xs font-semibold uppercase text-slate-400 block mb-2">Champion Ranking Metric</label>
            <select
              value={primaryMetric}
              onChange={(e) => setPrimaryMetric(e.target.value)}
              className="w-full bg-slate-900 text-white rounded-xl p-3 border border-slate-700 outline-none focus:border-blue-500 font-medium"
            >
              {taskType === 'classification' ? (
                <>
                  <option value="f1_score">F1 Score (Recommended)</option>
                  <option value="accuracy">Accuracy Score</option>
                  <option value="roc_auc">ROC AUC Score</option>
                </>
              ) : (
                <>
                  <option value="r2_score">R² Score (Recommended)</option>
                  <option value="rmse">RMSE (Lower is Better)</option>
                </>
              )}
            </select>
          </div>
        </div>

        {/* Algorithm List Preview */}
        <div className="bg-slate-900/60 rounded-xl p-4 border border-slate-800 text-xs text-slate-400">
          <span className="font-semibold text-slate-300 block mb-2">Models to be trained in parallel:</span>
          <div className="flex flex-wrap gap-2">
            {taskType === 'classification'
              ? ['Logistic Regression', 'Decision Tree Classifier', 'Random Forest Classifier', 'XGBoost Classifier'].map((m) => (
                  <span key={m} className="px-3 py-1 bg-slate-800 text-blue-300 rounded-lg border border-slate-700 font-mono">
                    {m}
                  </span>
                ))
              : ['Linear Regression', 'Decision Tree Regressor', 'Random Forest Regressor', 'XGBoost Regressor'].map((m) => (
                  <span key={m} className="px-3 py-1 bg-slate-800 text-blue-300 rounded-lg border border-slate-700 font-mono">
                    {m}
                  </span>
                ))}
          </div>
        </div>

        {/* Submit Button */}
        <button
          onClick={handleTrain}
          disabled={loading}
          className="w-full py-4 rounded-xl bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white font-bold text-base shadow-xl shadow-blue-600/25 transition-all flex items-center justify-center space-x-2 disabled:opacity-50"
        >
          {loading ? (
            <>
              <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
              <span>Training Models & Computing Leaderboard...</span>
            </>
          ) : (
            <>
              <Sparkles className="w-5 h-5" />
              <span>Start Model Suite Training</span>
            </>
          )}
        </button>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 flex items-center space-x-3 text-sm">
          <AlertCircle className="w-5 h-5 flex-shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {/* Results Leaderboard Box */}
      {results && (
        <div className="glass-card rounded-2xl p-8 border border-emerald-500/30 bg-emerald-500/5 space-y-6">
          <div className="flex items-center space-x-3 text-emerald-400 font-bold text-xl">
            <Trophy className="w-7 h-7 text-amber-400" />
            <span>Training & Selection Complete!</span>
          </div>

          <div className="bg-slate-900/80 p-5 rounded-xl border border-slate-800 flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
            <div>
              <span className="text-xs uppercase text-slate-400 font-semibold">Champion Model Selected</span>
              <h4 className="text-2xl font-extrabold text-white mt-1">{results.best_model_name}</h4>
              <p className="text-xs text-slate-400 mt-1">Saved automatically as <code className="text-blue-400 font-mono">best_model.pkl</code></p>
            </div>
            <div className="bg-blue-600/20 px-6 py-3 rounded-xl border border-blue-500/30 text-right">
              <span className="text-xs text-blue-300 font-semibold uppercase">{results.primary_metric}</span>
              <span className="text-3xl font-extrabold text-blue-400 block">{results.best_score}</span>
            </div>
          </div>

          {/* Model Comparison Table */}
          <div>
            <h5 className="text-sm font-semibold text-slate-300 mb-3">Model Benchmark Leaderboard</h5>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm text-slate-300">
                <thead>
                  <tr className="bg-slate-900 text-xs uppercase text-slate-400">
                    <th className="p-3">Model Name</th>
                    <th className="p-3">Accuracy / R²</th>
                    <th className="p-3">Precision / MAE</th>
                    <th className="p-3">Recall / RMSE</th>
                    <th className="p-3">F1 Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {Object.entries(results.leaderboard || {}).map(([modelName, metrics]) => (
                    <tr
                      key={modelName}
                      className={modelName === results.best_model_name ? 'bg-blue-600/10 font-bold text-white' : ''}
                    >
                      <td className="p-3 flex items-center space-x-2">
                        {modelName === results.best_model_name && <CheckCircle2 className="w-4 h-4 text-emerald-400" />}
                        <span>{modelName}</span>
                      </td>
                      <td className="p-3 font-mono">{metrics.accuracy ?? metrics.r2_score ?? 'N/A'}</td>
                      <td className="p-3 font-mono">{metrics.precision ?? metrics.mae ?? 'N/A'}</td>
                      <td className="p-3 font-mono">{metrics.recall ?? metrics.rmse ?? 'N/A'}</td>
                      <td className="p-3 font-mono text-blue-400">{metrics.f1_score ?? metrics.r2_score ?? 'N/A'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
