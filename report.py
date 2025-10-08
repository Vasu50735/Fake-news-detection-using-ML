import pandas as pd
import io
from datetime import datetime


def generate_csv_report(article_text, prediction, confidence, summary):
    """Generate a CSV report of the fake news analysis."""
    data = {
        'Timestamp': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        'Prediction': [prediction],
        'Confidence_Score': [f"{confidence:.2%}"],
        'Summary': [summary],
        'Article_Text': [article_text[:500] + '...' if len(article_text) > 500 else article_text]
    }
    df = pd.DataFrame(data)
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue()
