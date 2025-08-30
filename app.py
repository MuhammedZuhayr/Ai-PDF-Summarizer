from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import fitz  
import re
import json
import os
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from keybert import KeyBERT
import nltk
from nltk.tokenize import sent_tokenize
import logging
from pathlib import Path
import traceback
from datetime import datetime

try:
    nltk.data.find('tokenizers/punkt')
    print("✅ punkt tokenizer found")
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
    print("✅ punkt_tab tokenizer found")
except LookupError:
    print("Downloading NLTK punkt_tab tokenizer...")
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.download('stopwords', quiet=True)
    print("✅ stopwords downloaded")
except:
    print("⚠️  Could not download stopwords")

app = Flask(__name__)

CORS(app, resources={
    r"/*": {
        "origins": ["http://localhost:5000", "http://127.0.0.1:5000"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  


Path("uploads").mkdir(exist_ok=True)
Path("static").mkdir(exist_ok=True)
Path("templates").mkdir(exist_ok=True)

print("Loading AI models...")
try:
    sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
    keyword_model = KeyBERT('all-MiniLM-L6-v2')
    print("✅ Models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    raise


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PDFSummarizer:
    def __init__(self):
        self.sentence_model = sentence_model
        self.keyword_model = keyword_model
    
    def extract_text_from_pdf(self, pdf_path):
        """Extract text from PDF using PyMuPDF with enhanced error handling"""
        try:
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
                
            doc = fitz.open(pdf_path)
            full_text = ""
            total_pages = len(doc)
            
            logger.info(f"Processing PDF with {total_pages} pages")
            
            for page_num in range(total_pages):
                try:
                    page = doc.load_page(page_num)
                    text = page.get_text()
                    if text.strip():  
                        full_text += text + "\n"
                except Exception as e:
                    logger.warning(f"Error processing page {page_num}: {e}")
                    continue
            
            doc.close()
            
            if not full_text.strip():
                raise ValueError("No readable text found in PDF. This might be a scanned document or image-based PDF.")
                
            logger.info(f"Successfully extracted {len(full_text)} characters from PDF")
            return full_text
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {str(e)}")
            return None
    
    def detect_sections(self, text):
        """Detect academic paper sections using improved regex patterns"""
        section_patterns = {
            'abstract': r'\b(abstract|summary)\b',
            'introduction': r'\b(introduction|1\.\s*introduction|background|1\s+introduction)\b',
            'methods': r'\b(methods|methodology|2\.\s*methods|materials and methods|experimental setup|2\s+methods)\b',
            'results': r'\b(results|3\.\s*results|findings|outcomes|3\s+results)\b',
            'discussion': r'\b(discussion|4\.\s*discussion|analysis|4\s+discussion)\b',
            'conclusion': r'\b(conclusion|conclusions|5\.\s*conclusion|summary|5\s+conclusion)\b',
            'references': r'\b(references|bibliography|citations|reference list)\b'
        }
        
        sections = {}
        text_lower = text.lower()
        
       
        section_positions = []
        for section_name, pattern in section_patterns.items():
            matches = list(re.finditer(pattern, text_lower, re.IGNORECASE | re.MULTILINE))
            for match in matches:
                
                start_pos = match.start()
                
                before_text = text_lower[max(0, start_pos - 50):start_pos]
                after_text = text_lower[match.end():match.end() + 50]
                
                if '\n' in before_text or start_pos < 50:  
                    section_positions.append((start_pos, section_name))
        
       
        section_positions = list(set(section_positions))
        section_positions.sort()
        
        
        for i, (start_pos, section_name) in enumerate(section_positions):
            if i < len(section_positions) - 1:
                end_pos = section_positions[i + 1][0]
                section_text = text[start_pos:end_pos]
            else:
                section_text = text[start_pos:]
            
            
            lines = section_text.split('\n')
           
            if len(lines) > 1:
                section_text = '\n'.join(lines[1:])
            
            section_text = section_text.strip()
            
        
            if len(section_text) > 100 and len(section_text.split()) > 10:
                sections[section_name] = section_text
        
     
        if not sections and len(text.strip()) > 200:
        
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            if len(paragraphs) > 1:
                mid_point = len(paragraphs) // 2
                sections['content_part_1'] = '\n\n'.join(paragraphs[:mid_point])
                sections['content_part_2'] = '\n\n'.join(paragraphs[mid_point:])
            else:
                sections['content'] = text
        
        logger.info(f"Detected sections: {list(sections.keys())}")
        return sections
    
    def safe_sentence_tokenize(self, text):
        """FIXED: Robust sentence tokenization with fallbacks"""
        try:
            
            return sent_tokenize(text)
        except LookupError as e:
            logger.warning(f"NLTK tokenizer failed: {e}")
            
            return self.regex_sentence_split(text)
        except Exception as e:
            logger.error(f"Sentence tokenization error: {e}")
            return self.regex_sentence_split(text)
    
    def regex_sentence_split(self, text):
        """FALLBACK: Simple regex-based sentence splitting"""
       
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10 and len(sentence.split()) > 3: 
                cleaned_sentences.append(sentence)
        return cleaned_sentences if cleaned_sentences else [text[:200] + "..."]
    
    def generate_summary(self, text, summary_level="medium", num_clusters=5):
        """Generate summary with improved error handling and clustering - FIXED tokenization"""
        if not text or len(text.strip()) < 50:
            return ["Text too short to summarize."]
        
        try:
           
            text = re.sub(r'\s+', ' ', text.strip())
            
            
            sentences = self.safe_sentence_tokenize(text)
            if len(sentences) < 2:
                return sentences
            
            
            meaningful_sentences = [s for s in sentences if len(s.split()) > 5]
            if not meaningful_sentences:
                return sentences[:3]
            
            sentences = meaningful_sentences
            
            
            if summary_level == "short":
                actual_clusters = min(3, len(sentences))
            elif summary_level == "medium":
                actual_clusters = min(5, len(sentences))
            else: 
                actual_clusters = min(8, len(sentences))
            
            
            embeddings = self.sentence_model.encode(sentences)
            
            if len(embeddings) == 0:
                return ["Could not process text for summarization."]
            
            
            if len(sentences) <= actual_clusters:
                
                if summary_level == "short":
                    return sentences[:2]
                elif summary_level == "medium":
                    return sentences[:4]
                else:
                    return sentences
                
            kmeans = KMeans(
                n_clusters=actual_clusters, 
                random_state=42, 
                n_init=10,
                max_iter=300
            )
            labels = kmeans.fit_predict(embeddings)
            cluster_centers = kmeans.cluster_centers_
            
            selected_sentences = []
            
            
            for i in range(actual_clusters):
                cluster_indices = [j for j, label in enumerate(labels) if label == i]
                if not cluster_indices:
                    continue
                
                cluster_embeddings = [embeddings[j] for j in cluster_indices]
                cluster_sentences = [sentences[j] for j in cluster_indices]
                
                
                similarities = cosine_similarity([cluster_centers[i]], cluster_embeddings)[0]
                
               
                ranked = sorted(zip(cluster_sentences, similarities, cluster_indices), 
                              key=lambda x: -x[1])
                
                
                if summary_level == "short":
                    selected = ranked[:1]
                elif summary_level == "medium":
                    selected = ranked[:2]
                elif summary_level == "detailed":
                    selected = ranked[:min(3, len(ranked))]
                else:
                    selected = ranked[:2]
                
                for sent, sim, orig_idx in selected:
                    if sent.strip() and len(sent.strip()) > 15:  
                        selected_sentences.append((orig_idx, sent.strip()))
            
            
            selected_sentences.sort(key=lambda x: x[0])
            result = [sent for idx, sent in selected_sentences]
            
            return result if result else sentences[:3]
            
        except Exception as e:
            logger.error(f"Error in summarization: {str(e)}\n{traceback.format_exc()}")
            
            try:
                sentences = self.regex_sentence_split(text)
                if summary_level == "short":
                    return sentences[:2]
                elif summary_level == "medium":
                    return sentences[:4]
                else:
                    return sentences[:6]
            except Exception as fallback_error:
                logger.error(f"Fallback summarization failed: {fallback_error}")
                
                words = text.split()
                chunk_size = 50 if summary_level == "short" else 100 if summary_level == "medium" else 150
                chunks = []
                for i in range(0, len(words), chunk_size):
                    chunk = ' '.join(words[i:i + chunk_size])
                    if chunk.strip():
                        chunks.append(chunk + "...")
                return chunks[:3] if chunks else ["Unable to process text."]
    
    def extract_keywords_for_mindmap(self, text, num_keywords=5):
        """Extract keywords with enhanced fallback methods - FIXED KeyBERT API"""
        try:
            if len(text.strip()) < 10:
                return ["Content"]
            
           
            clean_text = re.sub(r'\s+', ' ', text.strip())
            
            
            keywords = self.keyword_model.extract_keywords(
                clean_text, 
                keyphrase_ngram_range=(1, 3),
                stop_words='english',
                top_n=num_keywords, 
                use_mmr=True,  
                diversity=0.5
            )
            
            extracted_keywords = [kw[0] for kw in keywords] if keywords else []
            
            if not extracted_keywords:
               
                extracted_keywords = self._simple_keyword_extraction(clean_text, num_keywords)
            
            return extracted_keywords[:num_keywords]
            
        except Exception as e:
            logger.error(f"Error extracting keywords: {str(e)}")
            return self._simple_keyword_extraction(text, num_keywords)
    
    def _simple_keyword_extraction(self, text, num_keywords):
        """Simple fallback keyword extraction"""
        try:
            words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
            common_words = set(['that', 'this', 'with', 'from', 'they', 'been', 'have', 'will', 'were', 'said', 'each', 'which', 'their', 'time', 'would', 'there', 'could', 'other', 'after', 'first', 'well', 'many'])
            filtered_words = [w for w in words if w not in common_words]
            
           
            word_freq = {}
            for word in filtered_words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            
            top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
            return [word for word, freq in top_words[:num_keywords]] if top_words else ["Content"]
            
        except Exception as e:
            logger.error(f"Error in simple keyword extraction: {e}")
            return ["Key concept", "Main idea", "Important point"][:num_keywords]
    
    def generate_mindmap_data(self, sections_summary):
        """Generate hierarchical data for mind map visualization with error handling"""
        mindmap_data = {
            "name": "Research Paper",
            "children": []
        }
        
        if not sections_summary:
            return mindmap_data
        
        try:
            for section_name, summary_sentences in sections_summary.items():
                if not summary_sentences:
                    continue
                    
                
                if isinstance(summary_sentences, list):
                    section_text = " ".join(str(s) for s in summary_sentences)
                else:
                    section_text = str(summary_sentences)
                
                if len(section_text.strip()) < 20:
                    continue
                
                keywords = self.extract_keywords_for_mindmap(section_text, 3)
                
                section_node = {
                    "name": section_name.replace('_', ' ').title(),
                    "children": [{"name": keyword} for keyword in keywords if keyword]
                }
                
                if section_node["children"]:
                    mindmap_data["children"].append(section_node)
        
        except Exception as e:
            logger.error(f"Error generating mindmap data: {e}")
            mindmap_data["children"] = [{"name": "Summary Available", "children": [{"name": "Content processed"}]}]
        
        return mindmap_data


try:
    summarizer = PDFSummarizer()
    logger.info("PDF Summarizer initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize summarizer: {e}")
    raise

@app.route('/')
def index():
    """Serve the main HTML page with enhanced error handling"""
    try:
        if os.path.exists('templates/index.html'):
            return render_template('index.html')
        elif os.path.exists('index.html'):
            with open('index.html', 'r', encoding='utf-8') as f:
                return f.read()
        else:
            return f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>AI PDF Summarizer - Backend Ready</title>
                <style>
                    body {{ font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; line-height: 1.6; }}
                    .status {{ background: #d4edda; color: #155724; padding: 15px; border-radius: 8px; margin: 20px 0; }}
                    .endpoints {{ background: #f8f9fa; padding: 15px; border-radius: 8px; margin: 20px 0; }}
                    .test-btn {{ background: #007bff; color: white; padding: 10px 15px; text-decoration: none; border-radius: 5px; margin: 5px; display: inline-block; }}
                    .timestamp {{ color: #666; font-size: 0.9em; }}
                </style>
            </head>
            <body>
                <h1>🤖 AI Academic PDF Summarizer</h1>
                <div class="status">
                    ✅ <strong>Backend is running successfully!</strong><br>
                    All AI models loaded and ready to process PDFs.
                </div>
                
                <p><strong>Missing Frontend:</strong> Please place your <code>index.html</code> file in the same directory as this Python script or in a <code>templates/</code> folder.</p>
                
                <div class="endpoints">
                    <h3>Available API Endpoints:</h3>
                    <ul>
                        <li><strong>POST /upload</strong> - Upload and process PDF files</li>
                        <li><strong>GET /health</strong> - System health check</li>
                        <li><strong>POST /test-summary</strong> - Test text summarization</li>
                        <li><strong>GET /favicon.ico</strong> - Favicon handler</li>
                    </ul>
                </div>
                
                <h3>Quick Tests:</h3>
                <a href="/health" class="test-btn">🔍 Health Check</a>
                
                <div class="timestamp">
                    Server started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                </div>
            </body>
            </html>
            """
    except Exception as e:
        logger.error(f"Error serving index page: {e}")
        return f"Error loading page: {e}", 500

@app.route('/favicon.ico')
def favicon():
    """Handle favicon requests to prevent 404 errors"""
    try:
        return send_from_directory('static', 'favicon.ico')
    except:
        return '', 204

@app.route('/health', methods=['GET'])
def health_check():
    """Enhanced health check endpoint with detailed system info"""
    try:
        test_text = "This is a test sentence for model verification."
        embeddings = sentence_model.encode([test_text])
        
        test_keywords = keyword_model.extract_keywords(test_text, top_n=2) 
        
        test_sentences = summarizer.safe_sentence_tokenize(test_text)
        
        return jsonify({
            'status': 'healthy',
            'message': 'AI Academic PDF Summarizer Backend is running',
            'timestamp': datetime.now().isoformat(),
            'models_loaded': True,
            'embedding_test': 'passed',
            'keyword_test': 'passed',
            'tokenizer_test': 'passed',
            'upload_dir_exists': os.path.exists('uploads'),
            'max_file_size_mb': 16,
            'supported_formats': ['PDF'],
            'features': [
                'Section-wise summarization',
                'Multiple summary levels',
                'Mind map generation',
                'Keyword extraction',
                'Audio playback support'
            ]
        })
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/upload', methods=['POST'])
def upload_and_process():
    """Main endpoint to upload PDF and generate summary with comprehensive error handling - FIXED"""
    start_time = datetime.now()
    
    try:
       
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        summary_level = request.form.get('level', 'medium')
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({'error': 'Only PDF files are allowed. Please upload a PDF document.'}), 400
        
        
        valid_levels = ['short', 'medium', 'detailed']
        if summary_level not in valid_levels:
            summary_level = 'medium'
        
        upload_dir = 'uploads'
        os.makedirs(upload_dir, exist_ok=True)
        safe_filename = re.sub(r'[^\w\-_\.]', '_', file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        safe_filename = f"{timestamp}_{safe_filename}"
        file_path = os.path.join(upload_dir, safe_filename)
        
        try:
            file.save(file_path)
        except Exception as e:
            logger.error(f"Failed to save uploaded file: {e}")
            return jsonify({'error': 'Failed to save uploaded file'}), 500
        
        logger.info(f"Processing PDF: {file.filename} -> {safe_filename} with level: {summary_level}")
        
        
        full_text = summarizer.extract_text_from_pdf(file_path)
        if not full_text:
            try:
                os.remove(file_path)
            except:
                pass
            return jsonify({
                'error': 'Could not extract readable text from PDF. Please ensure the PDF contains selectable text (not scanned images).'
            }), 400
        
        word_count = len(full_text.split())
        if word_count < 50:
            try:
                os.remove(file_path)
            except:
                pass
            return jsonify({
                'error': f'PDF contains too little text ({word_count} words). Please upload a document with more content.'
            }), 400
        
        sections = summarizer.detect_sections(full_text)
        
        if not sections:
            try:
                os.remove(file_path)
            except:
                pass
            return jsonify({
                'error': 'Could not detect any readable content sections in the PDF. The document might be corrupted or contain only images.'
            }), 400
        
        
        sections_summary = {}
        processing_errors = []
        
        for section_name, section_text in sections.items():
            if section_name == 'references':
                continue  
            
            if len(section_text.strip()) > 100:  
                try:
                    summary = summarizer.generate_summary(section_text, summary_level)
                    if summary and any(len(s.strip()) > 5 for s in summary):
                        sections_summary[section_name] = summary
                    else:
                        
                        sentences = summarizer.regex_sentence_split(section_text)
                        sections_summary[section_name] = sentences[:3] if sentences else ["Content available but could not be summarized."]
                except Exception as e:
                    error_msg = f"Failed to summarize section '{section_name}': {str(e)}"
                    logger.warning(error_msg)
                    processing_errors.append(error_msg)
                    
                    
                    try:
                        sentences = summarizer.regex_sentence_split(section_text)
                        sections_summary[section_name] = sentences[:2] if sentences else ["Section content could not be processed."]
                    except Exception as regex_error:
                        logger.error(f"Even regex fallback failed for section {section_name}: {regex_error}")
                        words = section_text.split()[:50]  
                        sections_summary[section_name] = [' '.join(words) + "..."]
        
        if not sections_summary:
            try:
                os.remove(file_path)
            except:
                pass
            return jsonify({
                'error': 'No sections could be successfully processed for summarization.'
            }), 400
        
        
        mindmap_data = None
        try:
            mindmap_data = summarizer.generate_mindmap_data(sections_summary)
        except Exception as e:
            logger.warning(f"Failed to generate mindmap: {e}")
            mindmap_data = {"name": "Research Paper", "children": []}
        
        
        try:
            os.remove(file_path)
        except Exception as e:
            logger.warning(f"Could not delete uploaded file: {e}")
        
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        
        result = {
            'success': True,
            'filename': file.filename,
            'summary_level': summary_level,
            'sections': sections_summary,
            'mindmap': mindmap_data,
            'total_sections': len(sections_summary),
            'processing_time_seconds': round(processing_time, 2),
            'word_count': word_count,
            'warnings': processing_errors if processing_errors else None
        }
        
        logger.info(f"Successfully processed {file.filename} - {len(sections_summary)} sections summarized in {processing_time:.2f}s")
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error processing PDF: {str(e)}\n{traceback.format_exc()}")
        
        
        try:
            if 'file_path' in locals() and os.path.exists(file_path):
                os.remove(file_path)
        except:
            pass
            
        return jsonify({
            'error': f'Processing failed: {str(e)}',
            'processing_time_seconds': (datetime.now() - start_time).total_seconds()
        }), 500

@app.route('/test-summary', methods=['POST'])
def test_summary():
    """Test endpoint for summary generation without file upload - FIXED"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
            
        text = data.get('text', '')
        level = data.get('level', 'medium')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if level not in ['short', 'medium', 'detailed']:
            level = 'medium'
        
        start_time = datetime.now()
        
        summary = summarizer.generate_summary(text, level)
        keywords = summarizer.extract_keywords_for_mindmap(text)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return jsonify({
            'success': True,
            'summary': summary,
            'keywords': keywords,
            'level': level,
            'original_length': len(text),
            'summary_length': len(' '.join(summary)) if isinstance(summary, list) else len(str(summary)),
            'processing_time_seconds': round(processing_time, 2)
        })
        
    except Exception as e:
        logger.error(f"Error in test summary: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get server statistics"""
    try:
        upload_dir = 'uploads'
        return jsonify({
            'server_uptime': 'N/A',  
            'upload_directory_size': len(os.listdir(upload_dir)) if os.path.exists(upload_dir) else 0,
            'models_loaded': True,
            'max_file_size_mb': 16,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/fix-nltk', methods=['POST'])
def fix_nltk():
    """Download missing NLTK resources"""
    try:
        nltk.download('punkt_tab', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        return jsonify({
            'success': True,
            'message': 'NLTK resources downloaded successfully'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.errorhandler(413)
def too_large(e):
    logger.warning("File upload too large")
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

@app.errorhandler(500)
def internal_error(e):
    logger.error(f"Internal server error: {e}")
    return jsonify({'error': 'Internal server error. Please try again.'}), 500

@app.errorhandler(404)
def not_found(e):
    logger.warning(f"404 error: {request.url}")
    if request.path.endswith('/favicon.ico'):
        return '', 204
    return jsonify({'error': 'Endpoint not found'}), 404

def cleanup_old_uploads():
    """Clean up old uploaded files"""
    try:
        upload_dir = 'uploads'
        if not os.path.exists(upload_dir):
            return
        
        current_time = datetime.now()
        for filename in os.listdir(upload_dir):
            filepath = os.path.join(upload_dir, filename)
            if os.path.isfile(filepath):
                file_time = datetime.fromtimestamp(os.path.getctime(filepath))
                if (current_time - file_time).seconds > 3600:
                    try:
                        os.remove(filepath)
                        logger.info(f"Cleaned up old file: {filename}")
                    except Exception as e:
                        logger.warning(f"Could not delete old file {filename}: {e}")
    except Exception as e:
        logger.error(f"Error in cleanup: {e}")

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    cleanup_old_uploads()
    
    print("\n" + "=" * 70)
    print("🚀 AI Academic PDF Summarizer Backend Starting...")
    print("=" * 70)
    print("📚 Features:")
    print("   ✅ Section-wise PDF Summarization")
    print("   ✅ Summary Level Control (Short/Medium/Detailed)")
    print("   ✅ Visual Mind Map Data Generation")
    print("   ✅ Keyword Extraction with Fallbacks")
    print("   ✅ Enhanced Error Handling & Logging")
    print("   ✅ Favicon Support (No More 404s)")
    print("   ✅ File Cleanup & Management")
    print("   ✅ Comprehensive Health Checks")
    print("   ✅ FIXED: NLTK Tokenization Issues")
    print("\n🔧 Technologies:")
    print("   • PyMuPDF (Text Extraction)")
    print("   • sentence-transformers (Embeddings)")
    print("   • scikit-learn (K-Means Clustering)")
    print("   • KeyBERT (Keyword Extraction)")
    print("   • Flask + CORS (Web Framework)")
    print("   • NLTK (Text Processing)")
    print(f"\n🌐 Server starting on http://localhost:5000")
    print("🔍 Health check: http://localhost:5000/health")
    print("📊 Statistics: http://localhost:5000/stats")
    print("🔧 Fix NLTK: POST to http://localhost:5000/fix-nltk")
    print("=" * 70)
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n👋 Shutting down server...")
        cleanup_old_uploads()
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        print(f"❌ Server failed to start: {e}")