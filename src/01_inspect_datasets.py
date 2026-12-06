from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
source_a=root/"source_a"
source_b=root/"source_b"

def inspect_folder(folder):
    print("Folder",folder.name)
    if not folder.exists():
        print("Folder not found")
        return
    files=list(folder.rglob("*"))
    csv_files=[
        file for file in files
        if file.is_file() and file.suffix.lower()==".csv"
    ]
    print("CSV files found")
    for file in csv_files:
        print("File:",file.relative_to(root))
        try:
            df=pd.read_csv(file,nrows=5)
            print("Columns:")
            print(df.columns.tolist())
            print("First 5 records")
            print(df.to_string(index=False))
            print("Data types")
            print(df.dtypes.to_string())
        except Exception as error:
            print("Not able to read file")
inspect_folder(source_a)
input("Press Enter to inspect source_b...")
inspect_folder(source_b)
print("Dataset inspection completed")