import React, { useState } from 'react';
import { Binary, Upload, FileText, CheckCircle, AlertCircle, Play } from 'lucide-react';
import { predictCSV } from '../api';

export default function PredictionPage() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [predictionResults, setPredictionResults] = useState(null);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setSelectedFile(e.target.files[0]);
      setError(null);
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError('Please select a test CSV file.');
      return;
    }

    setLoading(true);
    setError(null);
    setPredictionResults(null);

    try {
      const res = await predictCSV(selectedFile);
      setPredictionResults(res);
    } catch (err) {
      setError(err.response?.data?.detail || 'Prediction failed. Ensure best_model.pkl is trained.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto py-8 px-4 space-y-8">
      <div className="text-center max-w-xl mx-auto">
        <h2 className="text-3xl font-bold text-white tracking-tight">Run Model Predictions</h2>
        <p className="text-slate-400 text-sm mt-2">
          Upload a new CSV dataset to generate predictions using the saved champion model (<code className="text-blue-400 font-mono">best_model.pkl</code>).
        </p>
      </div>

      {/* CSV File Upload Section */}
      <div className="glass-card rounded-2xl p-8 border border-slate-800 space-y-6">
        <div className="flex items-center space-x-3 text-blue-400 font-bold text-lg pb-4 border-b border-slate-800">
          <Binary className="w-6 h-6" />
          <span>Inference Input Batch CSV</span>
        </div>

        <div className="flex flex-col sm:flex-row items-center gap-4">
          <label className="flex-1 w-full flex items-center justify-between px-4 py-3 bg-slate-900 rounded-xl border border-slate-700 cursor-pointer hover:border-slate-600 transition-colors">
            <span className="text-sm text-slate-300 truncate">
              {selectedFile ? selectedFile.name : 'Select new CSV file for prediction...'}
            </span>
            <input type="file" accept=".csv" onChange={handleFileChange} className="hidden" />
            <Upload className="w-5 h-5 text-slate-400 ml-2 flex-shrink-0" />
          </label>

          <button
            onClick={handlePredict}
            disabled={loading || !selectedFile}
            className="w-full sm:w-auto px-8 py-3.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-white font-bold text-sm shadow-lg shadow-blue-600/25 transition-all flex items-center justify-center space-x-2 disabled:opacity-50"
          >
            {loading ? (
              <>
                <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                <span>Predicting...</span>
              </>
            ) : (
              <>
                <Play className="w-4 h-4" />
                <span>Run Prediction</span>
              </>
            )}
          </button>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 flex items-center space-x-3 text-sm">
          <AlertCircle className="w-5 h-5 flex-shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {/* JSON Prediction Results */}
      {predictionResults && (
        <div className="glass-card rounded-2xl p-6 border border-emerald-500/30 bg-emerald-500/5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center space-x-2 text-emerald-400 font-bold">
              <CheckCircle className="w-5 h-5" />
              <span>Predictions Generated Successfully!</span>
            </div>
            <span className="text-xs bg-slate-900 px-3 py-1 rounded-full text-slate-300 font-mono">
              Total Samples: {predictionResults.total_samples}
            </span>
          </div>

          <div>
            <h4 className="text-xs font-semibold uppercase text-slate-400 mb-2 flex items-center space-x-1">
              <FileText className="w-4 h-4 text-blue-400" />
              <span>Raw JSON Response</span>
            </h4>

            <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 max-h-96 overflow-y-auto">
              <pre className="text-xs font-mono text-blue-300 leading-relaxed">
                {JSON.stringify(predictionResults, null, 2)}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
