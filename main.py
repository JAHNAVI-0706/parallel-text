from utils.sentiment_analysis import score_paragraph

if __name__ == "__main__":
    with open("utils/randomparas.txt", "r", encoding="utf-8") as f:
        huge_text = f.read()

    # Split text into paragraphs
    chunks = huge_text.split("\n")

    for i, chunk in enumerate(chunks):
        if chunk.strip():  # Skip empty lines
            result = score_paragraph(chunk)
            print(f"Para {i+1} → {result['sentiment']} | "
                  f"Score: {result['score']} | "
                  f"(+{result['positive']}, -{result['negative']}, ~{result['neutral']})")
