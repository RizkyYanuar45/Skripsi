import os
from rouge_score import rouge_scorer
from crewai import LLM


def calculate_rouge_scores(reference: str, candidate: str) -> dict:
    """
    Menghitung skor ROUGE antara teks referensi dan teks kandidat.
    
    Args:
        reference: Teks referensi (hasil riset/research_task output)
        candidate: Teks kandidat (artikel final/editing_task output)
    
    Returns:
        Dictionary dengan skor ROUGE-1, ROUGE-2, dan ROUGE-L
        Setiap metrik memiliki precision, recall, dan fmeasure
    """
    # Inisialisasi scorer dengan metrik yang diinginkan
    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'], 
        use_stemmer=True
    )
    
    # Hitung skor
    scores = scorer.score(reference, candidate)
    
    # Format hasil menjadi dictionary yang mudah dibaca
    result = {}
    for metric, score in scores.items():
        result[metric] = {
            'precision': round(score.precision, 4),
            'recall': round(score.recall, 4),
            'fmeasure': round(score.fmeasure, 4)
        }
    
    return result


def get_rouge_summary(rouge_scores: dict) -> str:
    """
    Membuat ringkasan skor ROUGE dalam format string.
    
    Args:
        rouge_scores: Dictionary hasil dari calculate_rouge_scores
    
    Returns:
        String ringkasan skor ROUGE
    """
    summary_lines = ["ROUGE Evaluation Summary:"]
    
    for metric, scores in rouge_scores.items():
        summary_lines.append(
            f"  {metric.upper()}: P={scores['precision']:.2f} "
            f"R={scores['recall']:.2f} F1={scores['fmeasure']:.2f}"
        )
    
    # Hitung rata-rata F1
    avg_f1 = sum(s['fmeasure'] for s in rouge_scores.values()) / len(rouge_scores)
    summary_lines.append(f"  Average F1: {avg_f1:.2f}")
    
    return "\n".join(summary_lines)


def get_rouge_ai_summary(rouge_scores: dict) -> str:
    """
    Menggunakan AI Agent (ROUGE Score Analyst) untuk memberikan kesimpulan 
    berdasarkan skor ROUGE.
    
    Args:
        rouge_scores: Dictionary hasil dari calculate_rouge_scores
        
    Returns:
        String kesimpulan naratif dari AI
    """
    # Inisialisasi LLM untuk summarization
    # Menggunakan setting yang mirip dengan fast_checker untuk konsistensi
    summarizer_llm = LLM(
        model="deepseek/deepseek-v4-flash",
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        temperature=0.4,
        max_tokens=1000,
    )
    
    # Format skor untuk prompt
    scores_text = ""
    for metric, values in rouge_scores.items():
        scores_text += f"- {metric.upper()}: Precision={values['precision']}, Recall={values['recall']}, F1-Score={values['fmeasure']}\n"
    
    prompt = f"""
    Kamu adalah seorang ROUGE Score Analyst, pakar evaluasi kualitas teks menggunakan metrik NLP.
    
    Tugasmu adalah memberikan kesimpulan hasil evaluasi artikel berdasarkan skor ROUGE berikut:
    {scores_text}
    
    Berikan analisis singkat dan padat (maksimal 2 paragraf) dalam Bahasa Indonesia yang mencakup:
    1. Interpretasi kualitas artikel (seberapa efektif artikel merangkum referensi riset).
    2. Analisis teknis singkat:
       - ROUGE-1 (kosa kata/unigram)
       - ROUGE-2 (frasa/bigram)
       - ROUGE-L (struktur kalimat/Longest Common Subsequence)
    3. Kesimpulan akhir: Apakah artikel ini berkualitas tinggi atau perlu perbaikan lebih lanjut?
    
    Tuliskan jawaban langsung pada intinya dengan gaya bahasa profesional.
    """
    
    try:
        # Panggil LLM secara langsung
        response = summarizer_llm.call([{"role": "user", "content": prompt}])
        return response
    except Exception as e:
        return f"Kesimpulan AI tidak tersedia: {str(e)}"
