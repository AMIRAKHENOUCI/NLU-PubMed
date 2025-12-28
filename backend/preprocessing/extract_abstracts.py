import re

def extract_abstracts_from_xml(xml_text):
    """
    Extract only the content inside <AbstractText> tags
    """
    abstracts = re.findall(
        r"<AbstractText.*?>(.*?)</AbstractText>",
        xml_text,
        re.DOTALL
    )
    return abstracts


if __name__ == "__main__":
    input_path = "../data/raw/sample-0001.xml"
    output_path = "../data/processed/abstracts.txt"

    with open(input_path, "r", encoding="utf-8") as f:
        xml_content = f.read()

    abstracts = extract_abstracts_from_xml(xml_content)

    with open(output_path, "w", encoding="utf-8") as f:
        for abs_text in abstracts:
            f.write(abs_text.replace("\n", " ").strip() + "\n")

    print(f"{len(abstracts)} abstracts extracted successfully.")
