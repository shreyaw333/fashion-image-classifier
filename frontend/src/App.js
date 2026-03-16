import React, { useState, useEffect } from "react";
import "./App.css";
import Header from "./components/Header";
import ImageUpload from "./components/ImageUpload";
import PredictionResults from "./components/PredictionResults";
import { predictImage, checkHealth } from "./services/api";

export default function App() {
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const [modelLoaded, setModelLoaded] = useState(false);

  useEffect(() => {
    checkHealth()
      .then((h) => setModelLoaded(h.model_loaded))
      .catch(() => setModelLoaded(false));
  }, []);

  const handleImageSelect = async (file) => {
    setResult(null);
    setError(null);
    setLoading(true);
    try {
      const data = await predictImage(file);
      setResult(data);
    } catch (err) {
      const msg = err.response?.data?.detail || err.message || "Prediction failed.";
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <Header modelLoaded={modelLoaded} />
      <main className="main">
        <div className="hero">
          <h1>Fashion Image Classifier</h1>
          <p>Upload any clothing image and get instant AI-powered category predictions.</p>
        </div>

        <div className="grid">
          <ImageUpload onImageSelect={handleImageSelect} loading={loading} />
          <PredictionResults result={result} error={error} />
        </div>

        <p className="hint">Supports T-shirts, Trousers, Dresses, Coats, Shoes, Bags and more.</p>
      </main>
      <footer className="footer">
        Built with PyTorch · FastAPI · React &nbsp;|&nbsp;
        <a href="https://github.com" target="_blank" rel="noreferrer">GitHub</a>
      </footer>
    </div>
  );
}
