#!/usr/bin/env python3
"""
CareLens Medical Summarizer - Enhanced Backend with Test Dataset Integration
Complete Python-based medical Q&A summarization system for HackLLM
Now supports the provided test.json dataset format
"""

import os
import sys
import json
import pickle
import re
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

app = Flask(__name__)
CORS(app)

class MedicalSummarizer:
    def __init__(self):
        self.bm25 = None
        self.tfidf = None
        self.ranker = None
        self.sentences = []
        self.sentence_labels = []
        self.medical_terms = set()
        self.qa_data = []
        self.test_data = []
        self.processed_data = []
        
        # Medical term synonyms for better matching
        self.medical_synonyms = {
            'pain': ['ache', 'discomfort', 'hurt', 'soreness'],
            'medication': ['medicine', 'drug', 'prescription', 'treatment'],
            'symptom': ['sign', 'indication', 'manifestation'],
            'doctor': ['physician', 'healthcare provider', 'medical professional'],
            'treatment': ['therapy', 'cure', 'remedy', 'intervention'],
            'infection': ['contamination', 'sepsis', 'inflammatory condition'],
            'chronic': ['long-term', 'persistent', 'ongoing'],
            'acute': ['sudden', 'severe', 'immediate']
        }
        
        # Create directories
        os.makedirs('data', exist_ok=True)
        os.makedirs('models', exist_ok=True)
        os.makedirs('uploads', exist_ok=True)
    
    def load_test_dataset(self, file_path):
        """Load the test.json dataset with pre-categorized medical Q&A data"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                self.test_data = json.load(f)
            
            print(f"✅ Loaded {len(self.test_data)} medical Q&A entries from test dataset")
            
            # Extract medical terms from the dataset
            for entry in self.test_data:
                # Extract from questions and answers
                text = entry.get('question', '') + ' '
                for answer in entry.get('answers', []):
                    text += answer + ' '
                
                # Extract medical terms (simple approach - words > 4 chars)
                words = word_tokenize(text.lower())
                medical_words = [w for w in words if len(w) > 4 and w.isalpha()]
                self.medical_terms.update(medical_words)
            
            print(f"✅ Extracted {len(self.medical_terms)} medical terms")
            return True
            
        except Exception as e:
            print(f"❌ Error loading test dataset: {e}")
            return False
    
    def preprocess_test_data(self):
        """Convert test dataset to training format"""
        try:
            processed_sentences = []
            sentence_labels = []
            
            for entry in self.test_data:
                question = entry.get('question', '')
                context = entry.get('context', '')
                answers = entry.get('answers', [])
                
                # Combine all text
                full_text = f"{context} {' '.join(answers)}"
                
                if full_text.strip():
                    # Split into sentences
                    sentences = sent_tokenize(full_text)
                    
                    for sentence in sentences:
                        if len(sentence.strip()) > 10:  # Filter short sentences
                            processed_sentences.append(sentence.strip())
                            
                            # Label as relevant (1) if contains medical terms
                            is_medical = any(term in sentence.lower() for term in ['symptom', 'treatment', 'medicine', 'doctor', 'pain', 'infection'])
                            sentence_labels.append(1 if is_medical else 0)
            
            self.sentences = processed_sentences
            self.sentence_labels = sentence_labels
            
            print(f"✅ Processed {len(self.sentences)} sentences from test dataset")
            print(f"✅ Medical sentences: {sum(self.sentence_labels)} / {len(self.sentence_labels)}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error preprocessing test data: {e}")
            return False
    
    def train_ranker(self):
        """Train BM25 + TF-IDF + Logistic Regression model"""
        try:
            if not self.sentences:
                raise Exception("No processed sentences available for training")
            
            # Tokenize sentences for BM25
            tokenized_sentences = [word_tokenize(sent.lower()) for sent in self.sentences]
            stop_words = set(stopwords.words('english'))
            tokenized_sentences = [[w for w in sent if w not in stop_words and w.isalpha()] 
                                 for sent in tokenized_sentences]
            
            # Train BM25
            self.bm25 = BM25Okapi(tokenized_sentences)
            
            # Train TF-IDF
            self.tfidf = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2)
            )
            
            tfidf_features = self.tfidf.fit_transform(self.sentences)
            
            # Additional medical features
            medical_features = []
            for sentence in self.sentences:
                features = []
                sentence_lower = sentence.lower()
                
                # Medical term count
                medical_count = sum(1 for term in self.medical_terms if term in sentence_lower)
                features.append(medical_count / len(sentence.split()) if sentence.split() else 0)
                
                # Question indicators
                features.append(1 if '?' in sentence else 0)
                
                # Dosage/measurement indicators
                features.append(1 if any(x in sentence_lower for x in ['mg', 'ml', 'dose', 'daily', 'twice']) else 0)
                
                # Symptom indicators
                features.append(1 if any(x in sentence_lower for x in ['pain', 'ache', 'symptom', 'feel']) else 0)
                
                medical_features.append(features)
            
            medical_features = np.array(medical_features)
            
            # Combine TF-IDF and medical features
            combined_features = np.hstack([tfidf_features.toarray(), medical_features])
            
            # Train logistic regression
            self.ranker = LogisticRegression(random_state=42, max_iter=1000)
            self.ranker.fit(combined_features, self.sentence_labels)
            
            # Evaluate
            predictions = self.ranker.predict(combined_features)
            accuracy = accuracy_score(self.sentence_labels, predictions)
            
            print(f"✅ Model trained successfully!")
            print(f"✅ Training accuracy: {accuracy:.3f}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error training ranker: {e}")
            return False
    
    def save_models(self):
        """Save trained models"""
        try:
            with open('models/ranker.pkl', 'wb') as f:
                pickle.dump(self.ranker, f)
            
            with open('models/tfidf.pkl', 'wb') as f:
                pickle.dump(self.tfidf, f)
            
            with open('models/bm25.pkl', 'wb') as f:
                pickle.dump(self.bm25, f)
            
            with open('models/sentences.pkl', 'wb') as f:
                pickle.dump(self.sentences, f)
            
            with open('models/medical_terms.pkl', 'wb') as f:
                pickle.dump(self.medical_terms, f)
            
            print("✅ Models saved successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error saving models: {e}")
            return False
    
    def load_models(self):
        """Load trained models"""
        try:
            with open('models/ranker.pkl', 'rb') as f:
                self.ranker = pickle.load(f)
            
            with open('models/tfidf.pkl', 'rb') as f:
                self.tfidf = pickle.load(f)
            
            with open('models/bm25.pkl', 'rb') as f:
                self.bm25 = pickle.load(f)
            
            with open('models/sentences.pkl', 'rb') as f:
                self.sentences = pickle.load(f)
            
            with open('models/medical_terms.pkl', 'rb') as f:
                self.medical_terms = pickle.load(f)
            
            print("✅ Models loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            return False
    
    def find_relevant_sentences(self, question, top_k=10):
        """Find relevant sentences using BM25 and ranking model"""
        try:
            if not self.bm25 or not self.ranker:
                raise Exception("Models not loaded")
            
            # Tokenize query
            query_tokens = word_tokenize(question.lower())
            stop_words = set(stopwords.words('english'))
            query_tokens = [w for w in query_tokens if w not in stop_words and w.isalpha()]
            
            # Get BM25 scores
            bm25_scores = self.bm25.get_scores(query_tokens)
            
            # Get top candidates
            top_indices = np.argsort(bm25_scores)[-top_k*2:][::-1]  # Get more candidates
            
            candidate_sentences = [self.sentences[i] for i in top_indices]
            candidate_scores = [bm25_scores[i] for i in top_indices]
            
            if not candidate_sentences:
                return []
            
            # Re-rank using trained model
            tfidf_features = self.tfidf.transform(candidate_sentences)
            
            # Medical features for candidates
            medical_features = []
            for sentence in candidate_sentences:
                features = []
                sentence_lower = sentence.lower()
                
                # Medical term count
                medical_count = sum(1 for term in self.medical_terms if term in sentence_lower)
                features.append(medical_count / len(sentence.split()) if sentence.split() else 0)
                
                # Question indicators
                features.append(1 if '?' in sentence else 0)
                
                # Dosage/measurement indicators
                features.append(1 if any(x in sentence_lower for x in ['mg', 'ml', 'dose', 'daily', 'twice']) else 0)
                
                # Symptom indicators  
                features.append(1 if any(x in sentence_lower for x in ['pain', 'ache', 'symptom', 'feel']) else 0)
                
                medical_features.append(features)
            
            medical_features = np.array(medical_features)
            combined_features = np.hstack([tfidf_features.toarray(), medical_features])
            
            # Get relevance probabilities
            relevance_probs = self.ranker.predict_proba(combined_features)[:, 1]
            
            # Combine BM25 and model scores
            final_scores = 0.6 * np.array(candidate_scores) + 0.4 * relevance_probs
            
            # Sort by final score
            sorted_indices = np.argsort(final_scores)[::-1]
            
            relevant_sentences = []
            for i in sorted_indices[:top_k]:
                if final_scores[i] > 0.1:  # Threshold
                    relevant_sentences.append({
                        'sentence': candidate_sentences[i],
                        'score': float(final_scores[i]),
                        'bm25_score': float(candidate_scores[i]),
                        'relevance_prob': float(relevance_probs[i])
                    })
            
            return relevant_sentences
            
        except Exception as e:
            print(f"❌ Error finding relevant sentences: {e}")
            return []
    
    def generate_summaries(self, question, max_length=200):
        """Generate patient-friendly and clinician summaries"""
        try:
            relevant_sentences = self.find_relevant_sentences(question, top_k=8)
            
            if not relevant_sentences:
                return {
                    'patient_summary': "I couldn't find specific information about your question. Please consult with a healthcare professional for personalized advice.",
                    'clinician_summary': "Insufficient data to generate clinical summary. Recommend patient consultation.",
                    'confidence': 0.0,
                    'sources': []
                }
            
            # Sort by relevance for summary generation
            top_sentences = [s['sentence'] for s in relevant_sentences[:5]]
            
            # Patient-friendly summary (simpler language)
            patient_summary = self._create_patient_summary(top_sentences, question, max_length)
            
            # Clinician summary (more technical)
            clinician_summary = self._create_clinician_summary(top_sentences, question, max_length)
            
            # Calculate confidence
            avg_score = np.mean([s['score'] for s in relevant_sentences[:3]])
            confidence = min(avg_score * 2, 1.0)  # Scale to 0-1
            
            return {
                'patient_summary': patient_summary,
                'clinician_summary': clinician_summary,
                'confidence': confidence,
                'sources': relevant_sentences[:5],
                'medical_disclaimer': "⚠️ This information is for educational purposes only and should not replace professional medical advice. Always consult with a healthcare provider for medical concerns."
            }
            
        except Exception as e:
            print(f"❌ Error generating summaries: {e}")
            return {
                'patient_summary': f"Error generating summary: {e}",
                'clinician_summary': f"Error generating summary: {e}",
                'confidence': 0.0,
                'sources': []
            }
    
    def _create_patient_summary(self, sentences, question, max_length):
        """Create patient-friendly summary"""
        try:
            # Combine sentences
            combined_text = " ".join(sentences)
            
            # Simplify medical terms
            simplified_text = self._simplify_medical_terms(combined_text)
            
            # Create structured summary
            summary_parts = []
            
            # Add question context
            summary_parts.append(f"Regarding your question about {question.lower().rstrip('?')}:")
            
            # Add main information
            summary_parts.append(simplified_text[:max_length-100])
            
            # Add actionable advice
            if any(word in question.lower() for word in ['how', 'what', 'treatment', 'cure']):
                summary_parts.append("It's important to discuss these options with your doctor to find the best approach for your specific situation.")
            
            return " ".join(summary_parts)[:max_length]
            
        except Exception as e:
            return f"Error creating patient summary: {e}"
    
    def _create_clinician_summary(self, sentences, question, max_length):
        """Create clinician-focused summary"""
        try:
            # Combine sentences with medical terminology preserved
            combined_text = " ".join(sentences)
            
            # Create structured clinical summary
            summary_parts = []
            
            # Clinical context
            if any(word in question.lower() for word in ['symptom', 'sign', 'diagnosis']):
                summary_parts.append("Clinical presentation and differential considerations:")
            elif any(word in question.lower() for word in ['treatment', 'therapy', 'medication']):
                summary_parts.append("Treatment options and clinical recommendations:")
            else:
                summary_parts.append("Clinical information relevant to query:")
            
            # Add technical content
            summary_parts.append(combined_text[:max_length-100])
            
            # Add clinical note
            summary_parts.append("Individualized assessment and treatment planning recommended based on patient-specific factors.")
            
            return " ".join(summary_parts)[:max_length]
            
        except Exception as e:
            return f"Error creating clinician summary: {e}"
    
    def _simplify_medical_terms(self, text):
        """Simplify medical terminology for patient understanding"""
        replacements = {
            'hypertension': 'high blood pressure',
            'myocardial infarction': 'heart attack',
            'cerebrovascular accident': 'stroke',
            'pneumonia': 'lung infection',
            'gastroenteritis': 'stomach flu',
            'rhinitis': 'runny nose',
            'pharyngitis': 'sore throat',
            'analgesic': 'pain reliever',
            'antibiotic': 'infection-fighting medicine',
            'anti-inflammatory': 'swelling reducer'
        }
        
        simplified = text
        for medical_term, simple_term in replacements.items():
            simplified = re.sub(r'\b' + medical_term + r'\b', simple_term, simplified, flags=re.IGNORECASE)
        
        return simplified


# Initialize the summarizer
summarizer = MedicalSummarizer()

# HTML template for the web interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CareLens Medical Summarizer</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #2c5aa0 0%, #1e3c72 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 3em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        
        .main-content {
            padding: 40px;
        }
        
        .step {
            background: #f8f9ff;
            margin: 20px 0;
            padding: 30px;
            border-radius: 15px;
            border-left: 5px solid #4CAF50;
        }
        
        .step h2 {
            color: #2c5aa0;
            margin-bottom: 15px;
            font-size: 1.5em;
        }
        
        .step-number {
            background: #4CAF50;
            color: white;
            width: 30px;
            height: 30px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-right: 15px;
            font-weight: bold;
        }
        
        .upload-area {
            border: 3px dashed #ddd;
            padding: 40px;
            text-align: center;
            border-radius: 15px;
            transition: all 0.3s ease;
            cursor: pointer;
        }
        
        .upload-area:hover {
            border-color: #4CAF50;
            background: #f0fff4;
        }
        
        .btn {
            background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
            color: white;
            border: none;
            padding: 15px 30px;
            border-radius: 25px;
            cursor: pointer;
            font-size: 1em;
            margin: 10px;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3);
        }
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(76, 175, 80, 0.4);
        }
        
        .btn:disabled {
            background: #ccc;
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }
        
        .question-input {
            width: 100%;
            padding: 15px;
            border: 2px solid #ddd;
            border-radius: 10px;
            font-size: 1.1em;
            margin: 10px 0;
        }
        
        .summary-container {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-top: 30px;
        }
        
        .summary-box {
            background: #f8f9ff;
            padding: 25px;
            border-radius: 15px;
            border-left: 5px solid #2196F3;
        }
        
        .summary-box.patient {
            border-left-color: #4CAF50;
        }
        
        .summary-box.clinician {
            border-left-color: #FF9800;
        }
        
        .summary-box h3 {
            margin-bottom: 15px;
            color: #2c5aa0;
        }
        
        .confidence-bar {
            width: 100%;
            height: 20px;
            background: #eee;
            border-radius: 10px;
            overflow: hidden;
            margin: 15px 0;
        }
        
        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #ff4444 0%, #ffaa44 50%, #44ff44 100%);
            transition: width 0.5s ease;
        }
        
        .status {
            padding: 15px;
            border-radius: 10px;
            margin: 15px 0;
            text-align: center;
        }
        
        .status.success {
            background: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
        
        .status.error {
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
        
        .status.info {
            background: #cce7ff;
            color: #004085;
            border: 1px solid #b3d7ff;
        }
        
        .disclaimer {
            background: #fff3cd;
            color: #856404;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
            border-left: 5px solid #ffc107;
        }
        
        .demo-section {
            background: #e8f5e8;
            padding: 25px;
            border-radius: 15px;
            margin: 20px 0;
        }
        
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }
        
        .feature-card {
            background: white;
            padding: 25px;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        }
        
        .feature-icon {
            font-size: 3em;
            margin-bottom: 15px;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #3498db;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 20px auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        @media (max-width: 768px) {
            .summary-container {
                grid-template-columns: 1fr;
            }
            
            .header h1 {
                font-size: 2em;
            }
            
            .main-content {
                padding: 20px;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏥 CareLens</h1>
            <p>AI-Powered Medical Question & Answer Summarization</p>
            <p>Built for HackLLM 2024</p>
        </div>
        
        <div class="main-content">
            <!-- Features Overview -->
            <div class="feature-grid">
                <div class="feature-card">
                    <div class="feature-icon">🤖</div>
                    <h3>Custom AI Model</h3>
                    <p>BM25 + TF-IDF + Logistic Regression</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">👥</div>
                    <h3>Dual Perspectives</h3>
                    <p>Patient-friendly & Clinician summaries</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">🔍</div>
                    <h3>Source Tracking</h3>
                    <p>Highlights original answers</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">⚕️</div>
                    <h3>Medical Safety</h3>
                    <p>Built-in disclaimers & warnings</p>
                </div>
            </div>
            
            <!-- Step 1: Load Test Dataset -->
            <div class="step">
                <h2><span class="step-number">1</span>Load Medical Q&A Dataset</h2>
                <p>Upload your medical Q&A JSON file or use the integrated test dataset:</p>
                <div class="upload-area" onclick="document.getElementById('fileInput').click()">
                    <p>📁 Click to upload JSON file or use integrated test.json dataset</p>
                    <input type="file" id="fileInput" accept=".json" style="display: none;" onchange="uploadFile()">
                </div>
                <button class="btn" onclick="loadTestDataset()">Use Integrated Test Dataset</button>
                <div id="upload-status"></div>
            </div>
            
            <!-- Step 2: Process Data -->
            <div class="step">
                <h2><span class="step-number">2</span>Process Medical Data</h2>
                <p>Convert the Q&A data into a format suitable for training our custom model:</p>
                <button class="btn" id="preprocess-btn" onclick="preprocessData()" disabled>Preprocess Data</button>
                <div id="preprocess-status"></div>
            </div>
            
            <!-- Step 3: Train Model -->
            <div class="step">
                <h2><span class="step-number">3</span>Train Custom Model</h2>
                <p>Train the BM25 + TF-IDF + Logistic Regression model on medical data:</p>
                <button class="btn" id="train-btn" onclick="trainModel()" disabled>Train Model</button>
                <div id="train-status"></div>
            </div>
            
            <!-- Step 4: Ask Questions -->
            <div class="step">
                <h2><span class="step-number">4</span>Ask Medical Questions</h2>
                <p>Enter your medical question to get dual-perspective summaries:</p>
                <textarea class="question-input" id="medical-question" placeholder="Enter your medical question here (e.g., 'What are the symptoms of diabetes?')" rows="3"></textarea>
                <button class="btn" id="summarize-btn" onclick="generateSummary()" disabled>Generate Summaries</button>
                
                <!-- Demo Questions -->
                <div class="demo-section">
                    <h3>🎯 Try These Demo Questions:</h3>
                    <button class="btn" onclick="setDemoQuestion('What are the symptoms of diabetes?')">Diabetes Symptoms</button>
                    <button class="btn" onclick="setDemoQuestion('How do I treat high blood pressure?')">Blood Pressure Treatment</button>
                    <button class="btn" onclick="setDemoQuestion('What medications are used for asthma?')">Asthma Medications</button>
                </div>
                
                <div id="summary-results"></div>
            </div>
            
            <div class="disclaimer">
                <strong>⚠️ Medical Disclaimer:</strong> This system is for educational and demonstration purposes only. 
                It should never be used as a substitute for professional medical advice, diagnosis, or treatment. 
                Always consult with qualified healthcare professionals for medical concerns.
            </div>
        </div>
    </div>

    <script>
        let systemReady = false;
        
        async function loadTestDataset() {
            const statusDiv = document.getElementById('upload-status');
            statusDiv.innerHTML = '<div class="loading"><div class="spinner"></div><p>Loading integrated test dataset...</p></div>';
            
            try {
                const response = await fetch('/api/load_test_dataset', {
                    method: 'POST'
                });
                
                const result = await response.json();
                
                if (result.success) {
                    statusDiv.innerHTML = `<div class="status success">✅ ${result.message}</div>`;
                    document.getElementById('preprocess-btn').disabled = false;
                } else {
                    statusDiv.innerHTML = `<div class="status error">❌ ${result.message}</div>`;
                }
            } catch (error) {
                statusDiv.innerHTML = `<div class="status error">❌ Error: ${error.message}</div>`;
            }
        }
        
        async function uploadFile() {
            const fileInput = document.getElementById('fileInput');
            const file = fileInput.files[0];
            
            if (!file) return;
            
            const statusDiv = document.getElementById('upload-status');
            statusDiv.innerHTML = '<div class="loading"><div class="spinner"></div><p>Uploading and processing file...</p></div>';
            
            const formData = new FormData();
            formData.append('file', file);
            
            try {
                const response = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
                
                const result = await response.json();
                
                if (result.success) {
                    statusDiv.innerHTML = `<div class="status success">✅ ${result.message}</div>`;
                    document.getElementById('preprocess-btn').disabled = false;
                } else {
                    statusDiv.innerHTML = `<div class="status error">❌ ${result.message}</div>`;
                }
            } catch (error) {
                statusDiv.innerHTML = `<div class="status error">❌ Error: ${error.message}</div>`;
            }
        }
        
        async function preprocessData() {
            const statusDiv = document.getElementById('preprocess-status');
            statusDiv.innerHTML = '<div class="loading"><div class="spinner"></div><p>Processing medical data...</p></div>';
            
            try {
                const response = await fetch('/api/preprocess', {
                    method: 'POST'
                });
                
                const result = await response.json();
                
                if (result.success) {
                    statusDiv.innerHTML = `<div class="status success">✅ ${result.message}</div>`;
                    document.getElementById('train-btn').disabled = false;
                } else {
                    statusDiv.innerHTML = `<div class="status error">❌ ${result.message}</div>`;
                }
            } catch (error) {
                statusDiv.innerHTML = `<div class="status error">❌ Error: ${error.message}</div>`;
            }
        }
        
        async function trainModel() {
            const statusDiv = document.getElementById('train-status');
            statusDiv.innerHTML = '<div class="loading"><div class="spinner"></div><p>Training custom medical model...</p></div>';
            
            try {
                const response = await fetch('/api/train', {
                    method: 'POST'
                });
                
                const result = await response.json();
                
                if (result.success) {
                    statusDiv.innerHTML = `<div class="status success">✅ ${result.message}</div>`;
                    document.getElementById('summarize-btn').disabled = false;
                    systemReady = true;
                } else {
                    statusDiv.innerHTML = `<div class="status error">❌ ${result.message}</div>`;
                }
            } catch (error) {
                statusDiv.innerHTML = `<div class="status error">❌ Error: ${error.message}</div>`;
            }
        }
        
        function setDemoQuestion(question) {
            document.getElementById('medical-question').value = question;
        }
        
        async function generateSummary() {
            if (!systemReady) {
                alert('Please complete the setup steps first!');
                return;
            }
            
            const question = document.getElementById('medical-question').value;
            if (!question.trim()) {
                alert('Please enter a medical question');
                return;
            }
            
            const resultsDiv = document.getElementById('summary-results');
            resultsDiv.innerHTML = '<div class="loading"><div class="spinner"></div><p>Generating medical summaries...</p></div>';
            
            try {
                const response = await fetch('/api/summarize', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ question: question })
                });
                
                const result = await response.json();
                
                if (result.success) {
                    const data = result.data;
                    const confidencePercent = Math.round(data.confidence * 100);
                    
                    resultsDiv.innerHTML = `
                        <div class="summary-container">
                            <div class="summary-box patient">
                                <h3>🤗 Patient-Friendly Summary</h3>
                                <p>${data.patient_summary}</p>
                            </div>
                            <div class="summary-box clinician">
                                <h3>👨‍⚕️ Clinician Summary</h3>
                                <p>${data.clinician_summary}</p>
                            </div>
                        </div>
                        
                        <div style="margin-top: 20px;">
                            <strong>Confidence Level: ${confidencePercent}%</strong>
                            <div class="confidence-bar">
                                <div class="confidence-fill" style="width: ${confidencePercent}%"></div>
                            </div>
                        </div>
                        
                        <div class="disclaimer">
                            ${data.medical_disclaimer}
                        </div>
                    `;
                } else {
                    resultsDiv.innerHTML = `<div class="status error">❌ ${result.message}</div>`;
                }
            } catch (error) {
                resultsDiv.innerHTML = `<div class="status error">❌ Error: ${error.message}</div>`;
            }
        }
        
        // Auto-load test dataset on page load for demo
        window.onload = function() {
            setTimeout(() => {
                loadTestDataset();
            }, 1000);
        };
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/status')
def status():
    return jsonify({
        'status': 'running',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': summarizer.ranker is not None
    })

@app.route('/api/load_test_dataset', methods=['POST'])
def load_test_dataset():
    try:
        # Check if test.json exists in current directory or data directory
        test_file_paths = ['test.json', 'data/test.json', '../test.json']
        
        loaded = False
        for path in test_file_paths:
            if os.path.exists(path):
                if summarizer.load_test_dataset(path):
                    loaded = True
                    break
        
        if not loaded:
            return jsonify({
                'success': False,
                'message': 'Test dataset file not found. Please upload test.json or ensure it exists in the project directory.'
            })
        
        return jsonify({
            'success': True,
            'message': f'Successfully loaded {len(summarizer.test_data)} medical Q&A entries from test dataset'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error loading test dataset: {str(e)}'
        })

@app.route('/api/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'message': 'No file uploaded'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected'})
        
        if file and file.filename.endswith('.json'):
            filepath = os.path.join('uploads', file.filename)
            file.save(filepath)
            
            # Load the uploaded file
            if summarizer.load_test_dataset(filepath):
                return jsonify({
                    'success': True,
                    'message': f'Successfully uploaded and loaded {len(summarizer.test_data)} medical Q&A entries'
                })
            else:
                return jsonify({
                    'success': False,
                    'message': 'Error processing uploaded file'
                })
        else:
            return jsonify({
                'success': False,
                'message': 'Please upload a valid JSON file'
            })
            
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Upload error: {str(e)}'
        })

@app.route('/api/preprocess', methods=['POST'])
def preprocess_data():
    try:
        if not summarizer.test_data:
            return jsonify({
                'success': False,
                'message': 'No dataset loaded. Please load a dataset first.'
            })
        
        if summarizer.preprocess_test_data():
            return jsonify({
                'success': True,
                'message': f'Successfully processed {len(summarizer.sentences)} sentences from medical Q&A data'
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Error preprocessing data'
            })
            
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Preprocessing error: {str(e)}'
        })

@app.route('/api/train', methods=['POST'])
def train_model():
    try:
        if not summarizer.sentences:
            return jsonify({
                'success': False,
                'message': 'No processed data available. Please preprocess data first.'
            })
        
        if summarizer.train_ranker():
            summarizer.save_models()
            return jsonify({
                'success': True,
                'message': 'Medical summarization model trained successfully! Ready to answer questions.'
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Error training model'
            })
            
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Training error: {str(e)}'
        })

@app.route('/api/summarize', methods=['POST'])
def generate_summary():
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        
        if not question:
            return jsonify({
                'success': False,
                'message': 'Please provide a medical question'
            })
        
        if not summarizer.ranker:
            return jsonify({
                'success': False,
                'message': 'Model not trained. Please complete the training process first.'
            })
        
        result = summarizer.generate_summaries(question)
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Summarization error: {str(e)}'
        })

def main():
    """Main function to run the Flask app"""
    print("🏥 CareLens Medical Summarizer - Enhanced Backend")
    print("=" * 50)
    
    # Check if models exist
    if os.path.exists('models/ranker.pkl'):
        print("🔄 Loading existing models...")
        if summarizer.load_models():
            print("✅ Models loaded successfully")
        else:
            print("⚠️ Error loading models, will need to retrain")
    
    # Start Flask app
    print(f"🚀 Starting CareLens server...")
    print(f"🌐 Open your browser to: http://127.0.0.1:5000")
    print(f"📝 Upload test.json or use integrated dataset")
    print(f"🎯 Perfect for HackLLM demonstrations!")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

if __name__ == '__main__':
    main()
