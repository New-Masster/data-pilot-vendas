"""Run the Data Pilot data-preparation pipeline."""

from src.preprocess import preprocess_sales


def main() -> None:
    sales = preprocess_sales()
    print(f"Pipeline concluído: {len(sales)} linhas em data_processed/sales_clean.csv.")


if __name__ == "__main__":
    main()
