import React, { useCallback, useState } from "react";

export default function ImageUpload({ onImageSelect, loading }) {
  const [dragging, setDragging] = useState(false);
  const [preview, setPreview] = useState(null);

  const handleFile = useCallback(
    (file) => {
      if (!file || !file.type.startsWith("image/")) return;
      setPreview(URL.createObjectURL(file));
      onImageSelect(file);
    },
    [onImageSelect]
  );

  const onDrop = useCallback(
    (e) => {
      e.preventDefault();
      setDragging(false);
      handleFile(e.dataTransfer.files[0]);
    },
    [handleFile]
  );

  const onInputChange = (e) => handleFile(e.target.files[0]);

  return (
    <div
      className={`upload-zone ${dragging ? "upload-zone--drag" : ""} ${preview ? "upload-zone--filled" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      onClick={() => !loading && document.getElementById("fileInput").click()}
    >
      <input
        id="fileInput"
        type="file"
        accept="image/*"
        style={{ display: "none" }}
        onChange={onInputChange}
        disabled={loading}
      />

      {preview ? (
        <div className="preview-container">
          <img src={preview} alt="Preview" className="preview-img" />
          {loading && (
            <div className="preview-overlay">
              <div className="spinner" />
              <p>Classifying…</p>
            </div>
          )}
        </div>
      ) : (
        <div className="upload-placeholder">
          <div className="upload-icon">📷</div>
          <p className="upload-title">Drop a clothing image here</p>
          <p className="upload-subtitle">or click to browse · JPEG, PNG, WEBP</p>
        </div>
      )}
    </div>
  );
}
