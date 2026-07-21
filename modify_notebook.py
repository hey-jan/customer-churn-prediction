import nbformat as nbf

notebook_path = r"c:\customer-churn-prediction\notebooks\churn_prediction.ipynb"

# Read the notebook
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

# Create cells
md1 = nbf.v4.new_markdown_cell("## 1. Data Loading\nLet's load the IBM Telco Customer Churn dataset.")
code1 = nbf.v4.new_code_cell("""# Load the dataset
df = pd.read_csv('../data/WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Display the first 5 rows
display(df.head())

# Check the shape and basic info
print(f"Dataset shape: {df.shape}")
df.info()""")

md2 = nbf.v4.new_markdown_cell("## 2. Data Cleaning\nWe notice that `TotalCharges` is an object (string) type instead of a float. This is because there are blank spaces representing missing values. We will convert it to numeric and handle the missing data. We also drop the `customerID` column as it is not predictive.")
code2 = nbf.v4.new_code_cell("""# Convert TotalCharges to numeric, coercing errors to NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Check missing values
missing_values = df.isnull().sum()
print("Missing values before cleaning:\\n", missing_values[missing_values > 0])

# Drop rows with missing values
df.dropna(inplace=True)

# Drop customerID
df.drop('customerID', axis=1, inplace=True)

print(f"\\nDataset shape after cleaning: {df.shape}")""")

# Append cells
nb.cells.extend([md1, code1, md2, code2])

# Write back
with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook updated successfully.")
