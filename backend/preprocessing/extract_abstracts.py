import re
import nltk
import os
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context


nltk.download('punkt')
nltk.download('punkt_tab')

def force_segmentation(text):
    
    sentences = nltk.sent_tokenize(text)
    if len(sentences) <= 1:
        sentences = re.split(r'(?<=[.!?])\s+', text)
    return sentences

def extract_abstracts_from_xml(xml_text):
   
    
    raw_abstracts = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", xml_text, re.DOTALL | re.IGNORECASE)
    
    clean_sentences = []
    for abs_text in raw_abstracts:
       
        clean_text = re.sub(r'<.*?>', '', abs_text)
        
        clean_text = " ".join(clean_text.split())
        
        if clean_text:
            
            sentences = force_segmentation(clean_text)
            clean_sentences.extend(sentences) 
            
    return clean_sentences

if __name__ == "__main__":
    
    input_path = "../data/raw/sample-0001.xml"
    output_path = "../data/processed/abstracts.txt"

    if os.path.exists(input_path):
        with open(input_path, "r", encoding="utf-8") as f:
            xml_content = f.read()

        sentences = extract_abstracts_from_xml(xml_content)

        
        with open(output_path, "w", encoding="utf-8") as f:
            for sent in sentences:
                f.write(sent.strip() + "\n")

        print(f"Success: {len(sentences)} sentences extracted and segmented.")
        print(f"Output saved to: {os.path.abspath(output_path)}")
    else:
        print(f"Error: XML file not found at {os.path.abspath(input_path)}")