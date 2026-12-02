import pymupdf

pdf_path = "book.pdf"

document = pymupdf.open(pdf_path)

print("PDF loaded successfully!")
print("Total pages:", len(document))

page = document[26]
text = page.get_text()

print("\n--- Sample text from the book ---\n")
print(text)