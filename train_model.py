"""
train_model.py — SentiMBG
==========================
Latih Hierarchical SVM persis seperti notebook Hierarchical_SVM_MBG v5.
Menggunakan: Sastrawi, SMOTE, GridSearchCV 5-Fold, TF-IDF + SVM terpisah.

Cara pakai:
    python train_model.py --data dataset/Data_MBG_Final.csv

Output (folder model/):
    model/svm_level1.pkl    — SVM Level 1 (Netral vs Opini)
    model/svm_level2.pkl    — SVM Level 2 (Negatif vs Positif)
    model/tfidf_level1.pkl  — TF-IDF vectorizer Level 1
    model/tfidf_level2.pkl  — TF-IDF vectorizer Level 2
    model/model_info.pkl    — metadata
    model/model_info.json   — ringkasan JSON
"""

import argparse
import os
import re
import pickle
import json
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ── Path ─────────────────────────────────────────────────────────────────────
MODEL_DIR   = os.path.join(os.path.dirname(__file__), 'model')
PKL_SVM_L1  = os.path.join(MODEL_DIR, 'svm_level1.pkl')
PKL_SVM_L2  = os.path.join(MODEL_DIR, 'svm_level2.pkl')
PKL_TFIDF_L1 = os.path.join(MODEL_DIR, 'tfidf_level1.pkl')
PKL_TFIDF_L2 = os.path.join(MODEL_DIR, 'tfidf_level2.pkl')
PKL_INFO    = os.path.join(MODEL_DIR, 'model_info.pkl')

# ── Kamus Normalisasi ─────────────────────────────────────────────────────────
TEXT_NORMALISASI = {
    'ga':'tidak','gak':'tidak','nggak':'tidak','ngga':'tidak',
    'enggak':'tidak','tdk':'tidak','gk':'tidak',
    'yg':'yang','utk':'untuk','dgn':'dengan','dr':'dari',
    'bkn':'bukan','blm':'belum','sdh':'sudah','udah':'sudah',
    'tuh':'itu','nih':'ini','gitu':'begitu','gini':'begini',
    'msh':'masih','krn':'karena','karna':'karena','krna':'karena',
    'bgt':'banget','jg':'juga','sy':'saya',
    'mrk':'mereka','pd':'pada','sm':'sama','tp':'tapi',
    'tapi':'tetapi','klo':'kalau','kl':'kalau','kalau':'jika',
    'emang':'memang','emg':'memang','aja':'saja',
    'gimana':'bagaimana','kayak':'seperti','kayaknya':'sepertinya',
    'lagi':'sedang','lg':'sedang',
    'bener':'benar','beneran':'benar-benar',
    'mbg':'makan bergizi gratis','bgn':'badan gizi nasional',
    'sppg':'satuan pelayanan pemenuhan gizi',
    'pemda':'pemerintah daerah','pemkot':'pemerintah kota',
    'pemkab':'pemerintah kabupaten','pemprov':'pemerintah provinsi',
    'bpkp':'badan pengawasan keuangan dan pembangunan',
    'dpr':'dewan perwakilan rakyat','ri':'republik indonesia',
    'amp':''
}

# ── Lexicon ───────────────────────────────────────────────────────────────────
POSITIVE_WORDS = set([
    'bagus','baik','positif','mendukung','setuju','sukses','berhasil',
    'hebat','luar biasa','mantap','keren','sip','top','joss','asik',
    'suka','peduli','apresiasi','salut','hormat','dukung','percaya',
    'optimis','yakin','menyambut','menerima','puas','mantul','senang',
    'gembira','semangat','harapan','bangga','maju','bersyukur','berharap',
    'alhamdulillah','syukur','nikmat','sehat','efektif','tepat sasaran',
    'merata','terjangkau','higienis','berkualitas','ekonomi lokal',
    'umkm','petani','peternak','lapangan kerja','sejahtera','meningkat',
    'membaik','terbaik','bermanfaat','tepat','efisien',
])

NEGATIVE_WORDS = set([
    'buruk','jelek','negatif','menolak','gagal','korupsi','rugi',
    'kecewa','sedih','marah','benci','takut','khawatir','resah','kesal',
    'jengkel','muak','bohong','palsu','hoax','tipu','curang','salah',
    'masalah','keluhan','protes','tolak','kritik','ancaman','bahaya',
    'rusak','hancur','parah','susah','sulit','ribet','lambat','mahal',
    'boros','markup','koruptor','pencitraan','retorika','omong kosong',
    'tidak efektif','sia-sia','fiktif','skandal','memprihatinkan',
    'mengecewakan','tidak layak','amburadul','menyedihkan','tidak merata',
    'basi','hambar','sedikit','porsi kecil','kotor','berulat','ulat',
    'lalat','keracunan','muntah','diare','amis','mentah','nepotisme',
    'titipan','orang dalam','ordal','monopoli','politisasi','anggaran bengkak',
    'utang','mubazir','salah sasaran','terlambat','antre','berantakan',
    'kacau','distribusi macet','tidak rata','diskriminasi','gimmick',
    'beban apbn','asal-asalan','rendah kualitas','racun',
    'tidak','nggak','mengeluh',
])

LABEL_MAP = {
    'positive':'Positif','pos':'Positif','positif':'Positif',
    'negative':'Negatif','neg':'Negatif','negatif':'Negatif',
    'neutral' :'Netral', 'net':'Netral', 'netral' :'Netral',
}


# ── Inisialisasi Sastrawi (lazy, supaya tidak crash jika tidak terinstall) ─────
def _init_sastrawi():
    try:
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
            StopWordRemoverFactory, ArrayDictionary)
        from Sastrawi.StopWordRemover.StopWordRemover import StopWordRemover
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

        factory_sw  = StopWordRemoverFactory()
        stop_words  = factory_sw.get_stop_words()
        tambahan    = [
            'makan','bergizi','gratis','program','mbg','bgn',
            'https','co','pic','twitter','x','com','rt','amp','via','gt','lt',
            'hari','ini','itu','yang','dan','di','ke','dari','untuk',
            'dengan','pada','oleh','juga','sudah',
            'prabowo','gibran','presiden','wakil','menteri','indonesia','jakarta','sppg',
            'subianto','kabupaten','sekolah','pemerintah','siswa',
            'menu','porsi','nasi','lauk','sayur','susu','buah','telur','daging',
            'ayam','ikan','kotak','box','paket','makanan','minum','sarapan','siang',
            'anak','murid','pelajar','sd','smp','sma','paud','guru','orang',
            'tua','wali','masyarakat','rakyat','petugas','relawan','pengelola','dapur',
            'uji','coba','ujicoba','distribusi','salur','kirim','antar','masak',
            'saji','konsumsi','pantau','tinjau','kunjung','sosialisasi',
            'ada','adalah','bisa','akan','mau','ingin','sangat','begitu',
            'tersebut','seperti','secara','semua','banyak','beberapa','salah',
            'satu','dua','tetap','masih','kemarin','besok','nanti',
        ]
        all_sw   = list(set(stop_words + tambahan))
        sw_remover = StopWordRemover(ArrayDictionary(all_sw))
        stemmer    = StemmerFactory().create_stemmer()
        print(f'  Sastrawi siap. Stopword: {len(all_sw)}')
        return sw_remover, stemmer
    except ImportError:
        print('  ⚠ PySastrawi tidak terinstall. Gunakan: pip install PySastrawi')
        print('    Preprocessing akan berjalan tanpa stemming & stopword Sastrawi.')
        return None, None


def _normalize(text):
    words = str(text).split()
    return ' '.join(TEXT_NORMALISASI.get(w, w) for w in words)


def build_preprocess_fn(sw_remover, stemmer):
    """Buat fungsi preprocess sesuai ketersediaan Sastrawi."""
    def preprocess(text):
        text = str(text).lower()
        text = re.sub(r'@[A-Za-z0-9_]+', '', text)
        text = re.sub(r'http\S+|www\.\S+', '', text)
        text = re.sub(r'\bRT\b', '', text)
        text = re.sub(r'#[A-Za-z0-9_]+', '', text)
        text = re.sub(r'[^a-z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        text = _normalize(text)
        if sw_remover:
            text = sw_remover.remove(text)
        if stemmer:
            text = stemmer.stem(text)
        return text
    return preprocess


def lexicon_label(text):
    tokens = set(str(text).lower().split())
    pos = len(tokens & POSITIVE_WORDS)
    neg = len(tokens & NEGATIVE_WORDS)
    if pos > neg:   return 2, 'Positif'
    elif neg > pos: return 0, 'Negatif'
    else:           return 1, 'Netral'


def save_pkl(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
    print(f'  Disimpan: {os.path.basename(path)}  ({os.path.getsize(path)/1024:.1f} KB)')


# ── Main Training ─────────────────────────────────────────────────────────────
def train(data_path: str):
    print('\n' + '='*60)
    print('  1. LOAD DATA')
    print('='*60)
    df = pd.read_csv(data_path)

    if 'full_text' not in df.columns:
        raise ValueError('Kolom "full_text" tidak ditemukan.')

    # Gunakan kolom label jika ada, jika tidak buat via lexicon
    if 'label' in df.columns:
        df = df.dropna(subset=['full_text', 'label']).copy()
        df['label_clean'] = df['label'].astype(str).str.lower().str.strip().map(LABEL_MAP)
        df = df.dropna(subset=['label_clean'])
        label_map_num = {'Negatif': 0, 'Netral': 1, 'Positif': 2}
        df['label_num'] = df['label_clean'].map(label_map_num)
        print(f'  Kolom label  : ditemukan (label manual)')
    else:
        df = df.dropna(subset=['full_text']).copy()
        result = df['full_text'].apply(lambda x: lexicon_label(x))
        df['label_num']   = result.apply(lambda x: x[0])
        df['label_clean'] = result.apply(lambda x: x[1])
        print(f'  Kolom label  : tidak ada → gunakan lexicon otomatis')

    print(f'  Total data   : {len(df):,}')
    print(f'  Distribusi   : {dict(Counter(df["label_clean"]))}')

    print('\n' + '='*60)
    print('  2. INISIALISASI SASTRAWI')
    print('='*60)
    sw_remover, stemmer = _init_sastrawi()
    preprocess = build_preprocess_fn(sw_remover, stemmer)

    print('\n' + '='*60)
    print('  3. PREPROCESSING')
    print('='*60)
    print('  Mohon tunggu...')
    df['text_clean'] = df['full_text'].apply(preprocess)
    df = df[df['text_clean'].str.len() > 3].reset_index(drop=True)
    print(f'  Data tersisa : {len(df):,}')

    # ── Mapping Hierarchical ──
    # L1: 0=Netral, 1=Opini
    # L2: 0=Negatif, 1=Positif
    df['label_l1'] = df['label_num'].map({0: 1, 1: 0, 2: 1})
    df_opinion     = df[df['label_num'].isin([0, 2])].copy()
    df_opinion['label_l2'] = df_opinion['label_num'].map({0: 0, 2: 1})

    print('\n' + '='*60)
    print('  4. TF-IDF VECTORIZER')
    print('='*60)
    tfidf_l1 = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_l1     = tfidf_l1.fit_transform(df['text_clean'])
    y_l1     = df['label_l1'].values

    tfidf_l2 = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_l2     = tfidf_l2.fit_transform(df_opinion['text_clean'])
    y_l2     = df_opinion['label_l2'].values

    print(f'  TF-IDF L1 : {X_l1.shape}')
    print(f'  TF-IDF L2 : {X_l2.shape}')

    print('\n' + '='*60)
    print('  5. TRAIN-TEST SPLIT (80:20)')
    print('='*60)
    X_tr_l1, X_te_l1, y_tr_l1, y_te_l1 = train_test_split(
        X_l1, y_l1, test_size=0.2, random_state=42, stratify=y_l1)
    X_tr_l2, X_te_l2, y_tr_l2, y_te_l2 = train_test_split(
        X_l2, y_l2, test_size=0.2, random_state=42, stratify=y_l2)

    print(f'  L1 Train: {X_tr_l1.shape[0]} | Test: {X_te_l1.shape[0]}')
    print(f'  L2 Train: {X_tr_l2.shape[0]} | Test: {X_te_l2.shape[0]}')

    print('\n' + '='*60)
    print('  6. SMOTE — Penanganan Imbalance (Level 2)')
    print('='*60)
    min_cls_count = min(Counter(y_tr_l2).values())
    k_neighbors   = min(5, min_cls_count - 1)

    if k_neighbors >= 1 and len(set(y_tr_l2)) >= 2:
        try:
            smote = SMOTE(sampling_strategy='minority', k_neighbors=k_neighbors, random_state=42)
            X_tr_l2_sm, y_tr_l2_sm = smote.fit_resample(X_tr_l2, y_tr_l2)
            print(f'  SMOTE berhasil. Distribusi L2 setelah SMOTE: {dict(Counter(y_tr_l2_sm))}')
        except Exception as e:
            print(f'  SMOTE gagal ({e}), lanjut tanpa SMOTE.')
            X_tr_l2_sm, y_tr_l2_sm = X_tr_l2, y_tr_l2
    else:
        print('  Data tidak cukup untuk SMOTE, lanjut tanpa SMOTE.')
        X_tr_l2_sm, y_tr_l2_sm = X_tr_l2, y_tr_l2

    print('\n' + '='*60)
    print('  7. GRIDSEARCHCV — Training SVM')
    print('='*60)
    param_grid = {
        'C'     : [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma' : ['scale', 'auto'],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print('  GridSearchCV Level 1 (Netral vs Opini)... mohon tunggu')
    gs_l1 = GridSearchCV(
        SVC(class_weight='balanced', probability=True),
        param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1, verbose=0
    )
    gs_l1.fit(X_tr_l1, y_tr_l1)
    svm_l1 = gs_l1.best_estimator_
    print(f'  Best params L1 : {gs_l1.best_params_}')
    print(f'  Best F1    L1  : {gs_l1.best_score_:.4f}')

    print('\n  GridSearchCV Level 2 (Negatif vs Positif)... mohon tunggu')
    gs_l2 = GridSearchCV(
        SVC(class_weight='balanced', probability=True),
        param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1, verbose=0
    )
    gs_l2.fit(X_tr_l2_sm, y_tr_l2_sm)
    svm_l2 = gs_l2.best_estimator_
    print(f'  Best params L2 : {gs_l2.best_params_}')
    print(f'  Best F1    L2  : {gs_l2.best_score_:.4f}')

    print('\n' + '='*60)
    print('  8. EVALUASI')
    print('='*60)
    y_pred_l1 = svm_l1.predict(X_te_l1)
    y_pred_l2 = svm_l2.predict(X_te_l2)

    acc_l1  = accuracy_score(y_te_l1, y_pred_l1)
    prec_l1 = precision_score(y_te_l1, y_pred_l1, average='weighted', zero_division=0)
    rec_l1  = recall_score(y_te_l1, y_pred_l1, average='weighted', zero_division=0)
    f1_l1   = f1_score(y_te_l1, y_pred_l1, average='weighted', zero_division=0)

    acc_l2  = accuracy_score(y_te_l2, y_pred_l2)
    prec_l2 = precision_score(y_te_l2, y_pred_l2, average='weighted', zero_division=0)
    rec_l2  = recall_score(y_te_l2, y_pred_l2, average='weighted', zero_division=0)
    f1_l2   = f1_score(y_te_l2, y_pred_l2, average='weighted', zero_division=0)

    rep_l1 = classification_report(y_te_l1, y_pred_l1, target_names=['Netral','Opini'],
                                   output_dict=True)
    rep_l2 = classification_report(y_te_l2, y_pred_l2, target_names=['Negatif','Positif'],
                                   output_dict=True)

    print('\n  Level 1:')
    print(classification_report(y_te_l1, y_pred_l1, target_names=['Netral','Opini']))
    print('  Level 2:')
    print(classification_report(y_te_l2, y_pred_l2, target_names=['Negatif','Positif']))

    print('\n' + '='*60)
    print('  9. SIMPAN MODEL')
    print('='*60)
    save_pkl(svm_l1,   PKL_SVM_L1)
    save_pkl(svm_l2,   PKL_SVM_L2)
    save_pkl(tfidf_l1, PKL_TFIDF_L1)
    save_pkl(tfidf_l2, PKL_TFIDF_L2)

    info = {
        'trained_at'        : datetime.now().isoformat(),
        'data_path'         : data_path,
        'total_data'        : len(df),
        'label_distribution': dict(Counter(df['label_clean'])),
        'sastrawi_used'     : sw_remover is not None,
        'smote_used'        : True,
        'gridsearch_used'   : True,
        'level1': {
            'accuracy' : round(acc_l1, 4),
            'precision': round(prec_l1, 4),
            'recall'   : round(rec_l1, 4),
            'f1'       : round(f1_l1, 4),
            'best_params': gs_l1.best_params_,
            'report'   : rep_l1,
            'confusion_matrix': confusion_matrix(y_te_l1, y_pred_l1).tolist(),
        },
        'level2': {
            'available': True,
            'accuracy' : round(acc_l2, 4),
            'precision': round(prec_l2, 4),
            'recall'   : round(rec_l2, 4),
            'f1'       : round(f1_l2, 4),
            'best_params': gs_l2.best_params_,
            'report'   : rep_l2,
            'confusion_matrix': confusion_matrix(y_te_l2, y_pred_l2).tolist(),
        },
    }
    save_pkl(info, PKL_INFO)

    json_path = os.path.join(MODEL_DIR, 'model_info.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f'  Ringkasan  : {json_path}')

    print('\n' + '='*60)
    print('  SELESAI')
    print('='*60)
    print(f'  L1 — Akurasi: {acc_l1:.4f} | F1: {f1_l1:.4f}')
    print(f'  L2 — Akurasi: {acc_l2:.4f} | F1: {f1_l2:.4f}')
    print(f'  Model tersimpan di: {MODEL_DIR}/')
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Hierarchical SVM SentiMBG')
    parser.add_argument(
        '--data',
        default=os.path.join(os.path.dirname(__file__), 'dataset', 'Data_MBG_Final.csv'),
        help='Path ke CSV (kolom wajib: full_text; opsional: label)'
    )
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f'\nFile tidak ditemukan: {args.data}')
        print('Gunakan: python train_model.py --data path/ke/file.csv\n')
        exit(1)

    train(args.data)
