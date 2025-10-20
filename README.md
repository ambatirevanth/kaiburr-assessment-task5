# 🧾 Consumer Financial Complaints Classification (TASK5)

This project builds and evaluates **machine learning models** to classify consumer financial complaints into **four product categories** using the **Consumer Financial Protection Bureau (CFPB)** public dataset.  
All steps are implemented in the Jupyter notebook **`TASK5 (1).ipynb`**.

---

## 🎯 Project Goals
- Clean and preprocess CFPB complaint text  
- Handle class imbalance using undersampling  
- Engineer numeric and text-based features  
- Train and evaluate multiple ML models  
- Compare performance and generate predictions for new complaints  

---

## 📂 Data Source
- **Dataset:** [CFPB Consumer Complaints](https://files.consumerfinance.gov/ccdb/complaints.csv.zip)  
- The notebook downloads and extracts data using:
  ```python
  !wget -O complaints.csv.zip "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
  !unzip complaints.csv.zip
  ```

---

## 🏷️ Labels (Product Categories)

| Label | Category | Match Condition |
|--------|-----------|----------------|
| 0 | Credit reporting, repair, or other | Contains "credit" |
| 1 | Debt collection | Contains "debt" |
| 2 | Consumer loan | Contains "loan" but not "mortgage" |
| 3 | Mortgage | Contains "mortgage" |

Rows with unclear or missing categories are dropped.

---

## ⚙️ Environment Setup

### Required Libraries
```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk
```

---

## 🧠 Workflow Overview

### 1. Data Acquisition
- Download and load data from CFPB
- Read 100k rows into pandas DataFrame

### 2. Labeling & Text Consolidation
- Map product to `category_id`  
- Combine `Consumer complaint narrative` + `Issue` → `combined_text`  
- Drop missing or empty rows  

### 3. Class Balancing (Undersampling)
- Equalize all class counts to the minority category  

### 4. Exploratory Analysis & Feature Engineering
- Plot class distributions  
- Compute text length, word count, digit count, uppercase count, money symbol flag  

### 5. Text Cleaning
- Convert to lowercase  
- Remove URLs, numbers, punctuation  
- Normalize whitespace  

### 6. Modeling
- Split: `train_test_split(test_size=0.2, stratify=y, random_state=42)`  
- Vectorization: `TfidfVectorizer(ngram_range=(1,2), min_df=3, max_df=0.9)`  
- Models used:
  - **Multinomial Naive Bayes**
  - **Logistic Regression** (`class_weight='balanced'`)
  - **Linear SVC** (`class_weight='balanced'`)

### 7. Evaluation
- Metrics: accuracy and classification report  
- Confusion matrix plots  
- Optional ROC (micro-average) curves  



## 📊 Model Performance

| Model | Accuracy | Notes |
|--------|-----------|--------|
| Multinomial Naive Bayes | ≈ 0.931 | Simple and efficient |
| Logistic Regression | ≈ 0.943 | Balanced and robust |
| Linear SVC | ≈ 0.944 | Best overall performer |

---

## ▶️ How to Run

1. Open **`TASK5 (1).ipynb`** in **Jupyter Notebook**, **VS Code**, or **Google Colab**.  
2. Run the first cell to **download and unzip** the dataset.  
3. Execute the notebook sequentially.  
4. Check inline plots and model results.  
5. Use the inference section to test new complaint text.

---

## 📁 Repository Structure

```
├── TASK5 (1).ipynb       # Main notebook
├── README.md             # Project documentation
├── complaints.csv.zip     # Dataset (optional)               
```

---

## 📚 References
- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

## 📸 Screenshots Submission
<img width="1655" height="470" alt="Screenshot 2025-10-20 154003" src="https://github.com/user-attachments/assets/e2b4a0b0-25e1-4fa3-a609-36266f32dea7" />
<img width="1787" height="603" alt="Screenshot 2025-10-20 154016" src="https://github.com/user-attachments/assets/699f185c-35a7-4c6c-a5cc-59d7926230a5" />
<img width="1321" height="601" alt="Screenshot 2025-10-20 154055" src="https://github.com/user-attachments/assets/6b5cf9b4-136a-4936-808f-4b041d542406" />
<img width="1262" height="470" alt="Screenshot 2025-10-20 154212" src="https://github.com/user-attachments/assets/a341b1e9-d2c2-4f71-b925-24810c19e2a7" />
<img width="1240" height="405" alt="Screenshot 2025-10-20 154221" src="https://github.com/user-attachments/assets/64ca4178-d2bb-4693-92ed-d93458de9ab0" />
<img width="1234" height="423" alt="Screenshot 2025-10-20 154228" src="https://github.com/user-attachments/assets/d9328a26-bf05-475e-b975-86cbec960ac1" />
<img width="1252" height="361" alt="Screenshot 2025-10-20 154239" src="https://github.com/user-attachments/assets/d17c3b10-68b2-473b-a121-ea8d53a1c983" />
<img width="1576" height="676" alt="Screenshot 2025-10-20 154327" src="https://github.com/user-attachments/assets/a1913805-0afd-4b61-80b4-f337b5e9bf6a" />
<img width="1172" height="726" alt="Screenshot 2025-10-20 154502" src="https://github.com/user-attachments/assets/3664d21d-fd28-4e75-bca3-47eb7b8d168f" />


