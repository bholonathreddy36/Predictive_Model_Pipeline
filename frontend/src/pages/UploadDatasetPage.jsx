import React, { useState } from 'react';
import { UploadCloud, FileSpreadsheet, CheckCircle, AlertCircle, ArrowRight } from 'lucide-react';
import { uploadDataset } from '../api';

export default function UploadDatasetPage({ onUploadSuccess }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      if (file.name.endsWith('.csv')) {
        setSelectedFile(file);
        setError(null);
      } else {
        setError('Please select a valid CSV file.');
        setSelectedFile(null);
      }
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      if (file.name.endsWith('.csv')) {
        setSelectedFile(file);
        setError(null);
      } else {
        setError('Please drop a valid CSV file.');
      }
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);

    try {
      const result = await uploadDataset(selectedFile);
      setUploadResult(result);
      if (onUploadSuccess) onUploadSuccess(result);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to upload dataset.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto py-8 px-4">
      <div className="text-center mb-8">
        <h2 className="text-3xl font-bold text-white tracking-tight">Upload Dataset</h2>
        <p className="text-slate-400 mt-2 text-sm max-w-xl mx-auto">
          Upload your tabular data (CSV format) to begin automated feature engineering, model training, evaluation, and inference predictions.
        </p>
      </div>

      {/* Drag & Drop Area */}
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
        className="glass-card rounded-2xl p-10 border-2 border-dashed border-slate-700/80 hover:border-blue-500/50 transition-all duration-300 text-center cursor-pointer group"
      >
        <div className="w-16 h-16 rounded-full bg-blue-600/10 text-blue-400 mx-auto flex items-center justify-center mb-4 group-hover:scale-110 transition-transform">
          <UploadCloud className="w-8 h-8" />
        </div>

        <h3 className="text-lg font-semibold text-slate-200">
          {selectedFile ? selectedFile.name : 'Choose a file or drag & drop it here'}
        </h3>
        <p className="text-xs text-slate-500 mt-1">Supports CSV files up to 50MB</p>

        <label className="mt-6 inline-block">
          <input type="file" accept=".csv" onChange={handleFileChange} className="hidden" />
          <span className="px-5 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium text-sm border border-slate-700 cursor-pointer transition-colors">
            Browse Files
          </span>
        </label>
      </div>

      {/* Upload Button */}
      {selectedFile && (
        <div className="mt-6 flex justify-center">
          <button
            onClick={handleUpload}
            disabled={loading}
            className="flex items-center space-x-2 px-8 py-3.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-white font-semibold shadow-lg shadow-blue-600/25 transition-all disabled:opacity-50"
          >
            {loading ? (
              <>
                <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                <span>Uploading & Parsing...</span>
              </>
            ) : (
              <>
                <FileSpreadsheet className="w-5 h-5" />
                <span>Upload & Continue</span>
              </>
            )}
          </button>
        </div>
      )}

      {/* Error Banner */}
      {error && (
        <div className="mt-6 p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-400 text-sm flex items-center space-x-3">
          <AlertCircle className="w-5 h-5 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Upload Success Details */}
      {uploadResult && (
        <div className="mt-8 glass-card rounded-2xl p-6 border border-emerald-500/30 bg-emerald-500/5">
          <div className="flex items-center space-x-3 text-emerald-400 font-semibold mb-4">
            <CheckCircle className="w-6 h-6" />
            <span className="text-lg">Dataset Uploaded Successfully!</span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 text-center">
            <div className="bg-slate-900/60 p-4 rounded-xl border border-slate-800">
              <span className="text-xs text-slate-400 block uppercase">Rows</span>
              <span className="text-2xl font-bold text-white mt-1 block">{uploadResult.shape?.rows}</span>
            </div>
            <div className="bg-slate-900/60 p-4 rounded-xl border border-slate-800">
              <span className="text-xs text-slate-400 block uppercase">Columns</span>
              <span className="text-2xl font-bold text-white mt-1 block">{uploadResult.shape?.columns}</span>
            </div>
            <div className="bg-slate-900/60 p-4 rounded-xl border border-slate-800 col-span-2 sm:col-span-1">
              <span className="text-xs text-slate-400 block uppercase">File</span>
              <span className="text-sm font-semibold text-slate-300 mt-2 block truncate">{uploadResult.filename}</span>
            </div>
          </div>

          <div className="mt-6 flex justify-end">
            <button
              onClick={() => onUploadSuccess(uploadResult)}
              className="flex items-center space-x-2 text-sm font-semibold text-blue-400 hover:text-blue-300 transition-colors"
            >
              <span>Proceed to Dataset Preview</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
