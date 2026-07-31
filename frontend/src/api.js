import axios from 'axios';

const API_BASE_URL = 'http://127.0.0.1:8000/api';

export const uploadDataset = async (file) => {
  const formData = new FormData();
  formData.append('file', file);
  const response = await axios.post(`${API_BASE_URL}/upload-dataset`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' }
  });
  return response.data;
};

export const getDatasetSummary = async () => {
  const response = await axios.get(`${API_BASE_URL}/dataset-summary`);
  return response.data;
};

export const preprocessDataset = async (params) => {
  const response = await axios.post(`${API_BASE_URL}/preprocess`, params);
  return response.data;
};

export const trainModels = async (trainConfig) => {
  const response = await axios.post(`${API_BASE_URL}/train`, trainConfig);
  return response.data;
};

export const getEvaluationDashboard = async () => {
  const response = await axios.get(`${API_BASE_URL}/evaluation`);
  return response.data;
};

export const predictCSV = async (file) => {
  const formData = new FormData();
  formData.append('file', file);
  const response = await axios.post(`${API_BASE_URL}/predict`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' }
  });
  return response.data;
};

export const predictRow = async (features) => {
  const response = await axios.post(`${API_BASE_URL}/predict-row`, { features });
  return response.data;
};
