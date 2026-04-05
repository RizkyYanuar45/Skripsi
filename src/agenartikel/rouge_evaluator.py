"""
ROUGE Evaluator Module
Modul untuk mengevaluasi kualitas artikel menggunakan metrik ROUGE.
"""

from rouge_score import rouge_scorer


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
