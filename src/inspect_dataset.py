import pandas as pd
import json
import os
import sys

def inspect_dataset(file_path):
    print(f"Inspecting {file_path}...")
    
    # Check if file exists
    if not os.path.exists(file_path):
        print(f"File {file_path} does not exist.")
        sys.exit(1)

    # Basic file stats
    file_size_bytes = os.path.getsize(file_path)
    file_size_mb = file_size_bytes / (1024 * 1024)

    # Read a sample of the data to get column types
    sample_df = pd.read_csv(file_path, nrows=1000)
    columns = sample_df.columns.tolist()
    dtypes = {col: str(dtype) for col, dtype in sample_df.dtypes.items()}
    
    head_sample = sample_df.head(5).to_dict(orient="records")

    # Count rows by reading chunks (memory efficient)
    total_rows = 0
    missing_values = {col: 0 for col in columns}
    
    print("Reading chunks to count rows and missing values...")
    chunk_size = 100000
    for chunk in pd.read_csv(file_path, chunksize=chunk_size):
        total_rows += len(chunk)
        for col in columns:
            missing_values[col] += int(chunk[col].isnull().sum())
            
    print(f"Total rows: {total_rows}")

    inspection_results = {
        "file_path": file_path,
        "file_size_mb": round(file_size_mb, 2),
        "total_rows": total_rows,
        "columns": columns,
        "dtypes": dtypes,
        "missing_values": missing_values,
        "sample_data": head_sample
    }

    # Ensure docs directory exists
    os.makedirs("docs", exist_ok=True)

    # Save to JSON
    json_path = "docs/dataset_inspection.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(inspection_results, f, indent=4)
    print(f"Saved JSON report to {json_path}")

    # Generate and save Markdown report
    md_path = "docs/dataset_inspection.md"
    md_content = f"# Dataset Inspection Report\n\n"
    md_content += f"**File:** `{file_path}`\n"
    md_content += f"**Size:** {round(file_size_mb, 2)} MB\n"
    md_content += f"**Total Rows:** {total_rows}\n"
    md_content += f"**Total Columns:** {len(columns)}\n\n"
    
    md_content += "## Columns\n\n"
    md_content += "| Column Name | Data Type | Missing Values |\n"
    md_content += "|---|---|---|\n"
    for col in columns:
        md_content += f"| {col} | {dtypes[col]} | {missing_values[col]} |\n"
        
    md_content += "\n## Sample Data (First 5 Rows)\n\n"
    md_content += "```json\n"
    md_content += json.dumps(head_sample, indent=4)
    md_content += "\n```\n"

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"Saved Markdown report to {md_path}")

if __name__ == "__main__":
    inspect_dataset("data/raw/dataset.csv")
