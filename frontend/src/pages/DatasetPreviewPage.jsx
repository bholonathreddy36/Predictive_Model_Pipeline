import React, { useState, useEffect } from 'react';
import { Table, RefreshCw, AlertCircle, Sparkles, Filter, Check } from 'lucide-react';
import { getDatasetSummary, preprocessDataset } from '../api';

export default function DatasetPreviewPage({ onProceedToTrain }) {
  const [dataInfo, setDataInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Preprocessing config
  const [removeDuplicates, setRemoveDuplicates] = useState(true);
  const [numStrategy, setNumStrategy] = useState('median');
  const [catStrategy, setCatStrategy] = useState('mode');
  const [processing, setProcessing] = useState(false);
  const [processMsg, setProcessMsg] = useState('');

  const fetchSummary = async () => {
    setLoading(true);
    setError(null);
    try {
      const summary = await getDatasetSummary();
      setDataInfo(summary);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to fetch dataset summary. Upload a CSV file first.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchSummary();
  }, []);

  const handlePreprocess = async () => {
    setProcessing(true);
    setProcessMsg('');
    try {
      const res = await preprocessDataset({
        remove_duplicates: removeDuplicates,
        num_strategy: numStrategy,
        cat_strategy: catStrategy,
      });
      setDataInfo(res);
      setProcessMsg(`Cleaned! Removed ${res.duplicates_removed} duplicate rows & imputed missing values.`);
    } catch (err) {
      setError(err.response?.data?.detail || 'Preprocessing failed.');
    } finally {
      setProcessing(false);
    }
  };

  if (loading) {
    return (
      <div className="py-20 text-center text-slate-400">
        <div className="w-10 h-10 border-4 border-blue-500 border-t-transparent rounded-full animate-spin mx-auto mb-4"></div>
        <p>Loading Dataset Preview...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-2xl mx-auto py-16 px-4 text-center">
        <div className="p-6 rounded-2xl glass-card border-rose-500/30 bg-rose-500/10 text-rose-300">
          <AlertCircle className="w-10 h-10 mx-auto mb-3 text-rose-400" />
          <h3 className="text-lg font-bold">No Active Dataset</h3>
          <p className="text-sm mt-1 text-slate-400">{error}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-7xl mx-auto py-8 px-4 space-y-8">
      {/* Header Info */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-white tracking-tight">Dataset Preview & Cleaning</h2>
          <p className="text-slate-400 text-sm mt-1">Inspect shape, columns, missing values, and apply data cleaning strategies.</p>
        </div>
        <button
          onClick={fetchSummary}
          className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-700 text-sm font-medium self-start"
        >
          <RefreshCw className="w-4 h-4" />
          <span>Refresh Data</span>
        </button>
      </div>

      {/* Dataset Metrics Bar */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="glass-card p-5 rounded-2xl">
          <span className="text-xs text-slate-400 uppercase font-semibold">Total Rows</span>
          <span className="text-3xl font-extrabold text-white block mt-1">{dataInfo?.shape?.rows}</span>
        </div>
        <div className="glass-card p-5 rounded-2xl">
          <span className="text-xs text-slate-400 uppercase font-semibold">Total Columns</span>
          <span className="text-3xl font-extrabold text-white block mt-1">{dataInfo?.shape?.columns}</span>
        </div>
        <div className="glass-card p-5 rounded-2xl">
          <span className="text-xs text-slate-400 uppercase font-semibold">Missing Cells</span>
          <span className="text-3xl font-extrabold text-amber-400 block mt-1">
            {dataInfo?.missing_counts ? Object.values(dataInfo.missing_counts).reduce((a, b) => a + b, 0) : 0}
          </span>
        </div>
        <div className="glass-card p-5 rounded-2xl">
          <span className="text-xs text-slate-400 uppercase font-semibold">Columns Status</span>
          <span className="text-xl font-bold text-emerald-400 block mt-2">Ready for ML</span>
        </div>
      </div>

      {/* Preprocessing Toolbar */}
      <div className="glass-card rounded-2xl p-6 border border-slate-800">
        <div className="flex items-center space-x-2 text-blue-400 font-semibold mb-4">
          <Filter className="w-5 h-5" />
          <span>Automated Data Cleaning Options</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {/* Checkbox */}
          <div className="flex items-center space-x-3 bg-slate-900/60 p-4 rounded-xl border border-slate-800">
            <input
              type="checkbox"
              id="dedup"
              checked={removeDuplicates}
              onChange={(e) => setRemoveDuplicates(e.target.checked)}
              className="w-5 h-5 accent-blue-600 rounded"
            />
            <label htmlFor="dedup" className="text-sm font-medium text-slate-200 cursor-pointer">
              Remove Duplicate Rows
            </label>
          </div>

          {/* Num Imputation */}
          <div className="bg-slate-900/60 p-4 rounded-xl border border-slate-800">
            <label className="text-xs text-slate-400 block font-medium mb-1">Numeric Missing Imputation</label>
            <select
              value={numStrategy}
              onChange={(e) => setNumStrategy(e.target.value)}
              className="w-full bg-slate-950 text-slate-200 text-sm rounded-lg p-2 border border-slate-700 outline-none"
            >
              <option value="median">Median (Recommended)</option>
              <option value="mean">Mean</option>
              <option value="zero">Zero (0)</option>
            </select>
          </div>

          {/* Cat Imputation */}
          <div className="bg-slate-900/60 p-4 rounded-xl border border-slate-800">
            <label className="text-xs text-slate-400 block font-medium mb-1">Categorical Imputation</label>
            <select
              value={catStrategy}
              onChange={(e) => setCatStrategy(e.target.value)}
              className="w-full bg-slate-950 text-slate-200 text-sm rounded-lg p-2 border border-slate-700 outline-none"
            >
              <option value="mode">Mode (Most Frequent)</option>
              <option value="missing">Flag as 'Missing'</option>
            </select>
          </div>
        </div>

        <div className="mt-6 flex flex-wrap items-center justify-between gap-4">
          <button
            onClick={handlePreprocess}
            disabled={processing}
            className="flex items-center space-x-2 px-6 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-white font-medium text-sm transition-all"
          >
            <Sparkles className="w-4 h-4" />
            <span>{processing ? 'Cleaning...' : 'Apply Data Cleaning'}</span>
          </button>

          {processMsg && (
            <span className="text-xs text-emerald-400 font-medium flex items-center space-x-1">
              <Check className="w-4 h-4" />
              <span>{processMsg}</span>
            </span>
          )}

          <button
            onClick={() => onProceedToTrain && onProceedToTrain(dataInfo)}
            className="px-6 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-sm transition-all shadow-lg shadow-emerald-600/20 ml-auto"
          >
            Proceed to Model Training →
          </button>
        </div>
      </div>

      {/* Dataset Table Preview */}
      <div className="glass-card rounded-2xl p-6 border border-slate-800 overflow-hidden">
        <h3 className="text-lg font-bold text-white mb-4 flex items-center space-x-2">
          <Table className="w-5 h-5 text-blue-400" />
          <span>Top 5 Rows Preview</span>
        </h3>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm text-slate-300 border-collapse">
            <thead>
              <tr className="bg-slate-900/80 text-xs uppercase text-slate-400 border-b border-slate-800">
                {dataInfo?.columns?.map((col) => (
                  <th key={col} className="p-3 font-semibold">
                    {col}
                    <span className="block text-[10px] text-blue-400 font-normal lowercase">
                      {dataInfo?.data_types?.[col]}
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {dataInfo?.head_five_rows?.map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-900/40 transition-colors">
                  {dataInfo?.columns?.map((col) => (
                    <td key={col} className="p-3 font-mono text-xs text-slate-200">
                      {row[col] !== null && row[col] !== undefined ? String(row[col]) : <span className="text-amber-400 font-semibold">null</span>}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
