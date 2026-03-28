// api.js
const express = require('express');
const fs = require('fs');
const path = require('path');

const router = express.Router();
const outputs = path.join(__dirname, '../../data/outputs');

function loadJSON(name){
  const p = path.join(outputs, name);
  if (!fs.existsSync(p)) {
    return null;
  }
  return JSON.parse(fs.readFileSync(p, 'utf-8'));
}

function readHistory() {
  return loadJSON('gan_history.json') || {};
}

function buildStatus() {
  const metrics = loadJSON('metrics_data.json') || {};
  const history = readHistory();
  const files = fs.existsSync(outputs) ? fs.readdirSync(outputs) : [];
  const privateArtifacts = files.filter(name => name.startsWith('synthetic_private_e') && name.endsWith('.npy'));

  return {
    availableArtifacts: files.length,
    privateVariants: privateArtifacts.length,
    hasSyntheticData: files.includes('synthetic_data.npy'),
    hasSyntheticLabels: files.includes('synthetic_labels.npy'),
    bestAccuracy: Object.entries(metrics).reduce((best, [name, values]) => {
      if (!values || typeof values.accuracy !== 'number') return best;
      if (!best || values.accuracy > best.accuracy) {
        return { name, accuracy: values.accuracy };
      }
      return best;
    }, null),
    generationMethod: history.method || 'unknown',
    privacyMetrics: history.privacy_metrics || {}
  };
}

function respondWithJson(res, fileName) {
  const data = loadJSON(fileName);
  if (!data) {
    return res.status(404).json({ error: `${fileName} not found` });
  }
  return res.json(data);
}

router.get('/pca', (req, res) => respondWithJson(res, 'pca_data.json'));
router.get('/distribution', (req, res) => respondWithJson(res, 'distribution_data.json'));
router.get('/metrics', (req, res) => respondWithJson(res, 'metrics_data.json'));
router.get('/status', (req, res) => res.json(buildStatus()));

module.exports = router;
