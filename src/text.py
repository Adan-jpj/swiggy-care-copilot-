import re, string, joblib
from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from nltk.stem import PorterStemmer

ROOT=Path(__file__).resolve().parents[1]
_STEM=PorterStemmer()

def clean_text(s):
    s=str(s).lower()
    s=re.sub(r'https?://\S+|www\.\S+',' ',s)
    s=re.sub(r'@\w+',' ',s)
    s=re.sub(r'#\w+',' ',s)
    s=re.sub(r'\border\s*#?ord\d+\b',' ',s)
    s=s.translate(str.maketrans('', '', string.punctuation))
    s=re.sub(r'\d+',' ',s)
    return ' '.join(s.split())

def preprocess(s):
    return ' '.join(_STEM.stem(w) for w in clean_text(s).split() if w not in ENGLISH_STOP_WORDS)

def train_ticket_model(tickets, root=ROOT):
    x_train,x_test,y_train,y_test=train_test_split(tickets.ticket_text,tickets.category,test_size=.2,random_state=42,stratify=tickets.category)
    pipe=Pipeline([('tfidf',TfidfVectorizer(preprocessor=preprocess,tokenizer=str.split,token_pattern=None)),('clf',LogisticRegression(max_iter=2000,C=4))])
    pipe.fit(x_train,y_train); pred=pipe.predict(x_test)
    joblib.dump(pipe,root/'models/ticket_tfidf_v1.pkl')
    return pipe,classification_report(y_test,pred,output_dict=True),confusion_matrix(y_test,pred,labels=sorted(tickets.category.unique())),(x_test,y_test,pred)

def tfidf_manual(corpus,doc_index,term):
    """Compute TF*IDF with the assignment's explicit raw term-count formula."""
    docs=[str(x).lower().split() for x in corpus]
    words=docs[doc_index]; tf=words.count(term.lower())/max(1,len(words))
    df=sum(term.lower() in set(d) for d in docs)
    import math
    return tf*math.log(len(docs)/max(1,df))

def classify_ticket(text):
    pipe=joblib.load(ROOT/'models/ticket_tfidf_v1.pkl')
    probs=pipe.predict_proba([text])[0]; i=probs.argmax()
    return str(pipe.classes_[i]),float(probs[i])
