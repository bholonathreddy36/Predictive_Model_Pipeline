import React, { useState } from 'react';
import Navbar from './components/Navbar';
import UploadDatasetPage from './pages/UploadDatasetPage';
import DatasetPreviewPage from './pages/DatasetPreviewPage';
import TrainModelsPage from './pages/TrainModelsPage';
import EvaluationDashboardPage from './pages/EvaluationDashboardPage';
import PredictionPage from './pages/PredictionPage';

export default function App() {
  const [activeTab, setActiveTab] = useState('upload');

  const renderActivePage = () => {
    switch (activeTab) {
      case 'upload':
        return <UploadDatasetPage onUploadSuccess={() => setActiveTab('preview')} />;
      case 'preview':
        return <DatasetPreviewPage onProceedToTrain={() => setActiveTab('train')} />;
      case 'train':
        return <TrainModelsPage onTrainingSuccess={() => setActiveTab('evaluation')} />;
      case 'evaluation':
        return <EvaluationDashboardPage />;
      case 'prediction':
        return <PredictionPage />;
      default:
        return <UploadDatasetPage onUploadSuccess={() => setActiveTab('preview')} />;
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      <Navbar activeTab={activeTab} setActiveTab={setActiveTab} />
      
      <main className="flex-1">
        {renderActivePage()}
      </main>

      <footer className="border-t border-slate-800/60 py-6 text-center text-xs text-slate-500">
        <p>Predictive Model Development & Evaluation Pipeline • Python, FastAPI & React</p>
      </footer>
    </div>
  );
}
