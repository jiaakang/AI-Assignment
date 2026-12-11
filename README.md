# Negation-Aware Sentiment Classification (prototype)

# Streamlit installation tutorial
https://docs.streamlit.io/get-started/installation/anaconda-distribution

# or just run the app from link (recommended)
https://ai-assignment-jhjxmnef9nenyegy3cratr.streamlit.app/


# run in terminal
# 1
D:\anaconda\Scripts\activate.bat D:\anaconda

# 2
conda --version
conda activate streamlitenv

# 3
python -m venv .venv
.venv\Scripts\activate          
pip install -r requirements.txt

# 4
streamlit run app.py


## Files
- `prepare_data.py` cleaning, 2-class labels, stratified train/test split
- `negation_features.py` next-word negation (paper) and contextual-opposite transforms
- `train_model.py` trains and evaluates all pipelines, saves them to `models/`
- `app.py` Streamlit interface
