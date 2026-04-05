from pathlib import Path


def create_project_structure(base_dir="."):
    """
    Tạo cấu trúc thư mục cho project dự đoán mức lương AI.

    Cấu trúc:
    base_dir/
    ├── data/
    │   ├── raw/
    │   ├── pre_processed/
    │   ├── results/
    │   └── visualize/
    ├── notebook/
    └── dashboard/
    """
    base_path = Path(base_dir)

    folders = [
        base_path / "data",
        base_path / "data" / "raw",
        base_path / "data" / "pre_processed",
        base_path / "data" / "results",
        base_path / "data" / "visualize",
        base_path / "notebook",
        base_path / "dashboard",
    ]

    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        print(f"[OK] Đã tạo hoặc đã tồn tại: {folder.resolve()}")

    print("\nHoàn tất tạo cấu trúc thư mục.")
    print("Hãy chép 2 file dữ liệu gốc vào thư mục: data/raw/")
    print(" - ai_job_dataset.csv")
    print(" - ai_job_dataset1.csv")


if __name__ == "__main__":
    # Tạo ngay trong thư mục hiện tại
    create_project_structure(".")