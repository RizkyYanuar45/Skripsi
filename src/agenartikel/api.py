#!/usr/bin/env python
"""
Flask API untuk Generasi Artikel dengan CrewAI
API ini menerima topik melalui POST request dan mengembalikan artikel yang dihasilkan.
"""

import re
import warnings
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS

from agenartikel.crew import Agenartikel
from agenartikel.rouge_evaluator import calculate_rouge_scores, get_rouge_ai_summary

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes


def extract_title_and_clean_content(content: str) -> tuple[str, str]:
    """
    Extract title from markdown content (first H1 heading)
    and return both the title and the content without that title.
    """
    # Cari H1 heading (# Title)
    match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
    if match:
        title = match.group(1).strip()
        # Hapus baris H1 dari konten
        # re.sub akan menghapus baris yang cocok, gunakan count=1
        cleaned_content = re.sub(r'^#\s+.+$\n?', '', content, count=1, flags=re.MULTILINE).strip()
        return title, cleaned_content
    
    # Jika tidak ada H1, ambil baris pertama yang tidak kosong
    lines = content.strip().split('\n')
    for i, line in enumerate(lines):
        trimmed_line = line.strip()
        if trimmed_line:
            title = re.sub(r'^#+\s*', '', trimmed_line)
            # Hapus baris pertama yang berisi "judul" ini
            cleaned_content = '\n'.join(lines[i+1:]).strip()
            return title, cleaned_content
    
    return "Untitled Article", content.strip()


@app.route('/generate', methods=['POST'])
def generate_article():
    """
    Endpoint untuk generate artikel.
    
    Request:
        - Method: POST
        - Content-Type: multipart/form-data atau application/x-www-form-urlencoded
        - Body: topic (string) - topik artikel yang akan digenerate
    
    Response:
        - success: boolean
        - title: string - judul artikel
        - content: string - isi artikel lengkap
        - fast_checker: string - hasil validasi dari fast checker agent
        - rouge_scores: object - skor evaluasi ROUGE (rouge1, rouge2, rougeL)
        - topic: string - topik yang diminta
        - error: string (hanya jika gagal)
    """
    try:
        # Ambil topic dari form data
        topic = request.form.get('topic', '').strip()
        
        if not topic:
            return jsonify({
                'success': False,
                'error': 'Topic is required. Please provide a topic in the form data.'
            }), 400
        
        # Siapkan inputs untuk crew
        inputs = {
            'topic': topic,
            'current_year': str(datetime.now().year)
        }
        
        # Jalankan crew untuk generate artikel
        crew_instance = Agenartikel().crew()
        result = crew_instance.kickoff(inputs=inputs)
        
        # Ambil output dari task-task yang dijalankan
        # tasks_output berisi output dari setiap task berurutan
        tasks_output = result.tasks_output if hasattr(result, 'tasks_output') else []
        
        # Default values
        content = ""
        fast_checker_result = ""
        research_output = ""
        
        # Parsing output dari setiap task
        # Urutan: research_task, writing_task, editing_task, fast_check_task
        if len(tasks_output) >= 1:
            # research_task adalah task ke-1 (index 0) - untuk reference ROUGE
            research_output = str(tasks_output[0].raw) if hasattr(tasks_output[0], 'raw') else str(tasks_output[0])
        
        if len(tasks_output) >= 3:
            # editing_task adalah task ke-3 (index 2) - berisi artikel final
            content = str(tasks_output[2].raw) if hasattr(tasks_output[2], 'raw') else str(tasks_output[2])
        
        if len(tasks_output) >= 4:
            # fast_check_task adalah task ke-4 (index 3) - berisi validasi
            fast_checker_result = str(tasks_output[3].raw) if hasattr(tasks_output[3], 'raw') else str(tasks_output[3])
        
        # Fallback jika tasks_output tidak tersedia
        if not content:
            content = str(result.raw) if hasattr(result, 'raw') else str(result)
        
        # Hitung skor ROUGE
        # Reference: hasil riset, Candidate: artikel final
        rouge_scores = {}
        rouge_summary = ""
        if research_output and content:
            try:
                rouge_scores = calculate_rouge_scores(research_output, content)
                # Generate kesimpulan menggunakan AI Agent role baru
                rouge_summary = get_rouge_ai_summary(rouge_scores)
            except Exception as rouge_error:
                rouge_scores = {'error': str(rouge_error)}
                rouge_summary = f"Gagal menghitung skor: {str(rouge_error)}"
        
        # Extract judul dan bersihkan konten
        title, cleaned_content = extract_title_and_clean_content(content)
        
        return jsonify({
            'success': True,
            'title': title,
            'content': cleaned_content,
            'fast_checker': fast_checker_result,
            'rouge_scores': rouge_scores,
            'rougeScores_summary': rouge_summary,
            'topic': topic
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'service': 'agenartikel-api',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/', methods=['GET'])
def index():
    """Root endpoint dengan informasi API."""
    return jsonify({
        'name': 'Agenartikel API',
        'description': 'API untuk generate artikel menggunakan AI Agents',
        'version': '1.0.0',
        'endpoints': {
            'POST /generate': 'Generate artikel. Form data: topic (string)',
            'GET /health': 'Health check',
            'GET /': 'API info'
        }
    })


def run_api():
    """Run the Flask API server."""
    print("=" * 50)
    print("🚀 AGENARTIKEL API SERVER")
    print("=" * 50)
    print("Server running on http://localhost:5000")
    print("\nEndpoints:")
    print("  POST /generate - Generate artikel (form data: topic)")
    print("  GET  /health   - Health check")
    print("  GET  /         - API info")
    print("=" * 50)
    
    app.run(host='0.0.0.0', port=5000, debug=False)


if __name__ == '__main__':
    run_api()
