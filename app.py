

from flask import Flask, render_template, request, jsonify
import pandas as pd
import re, os, io, base64, pickle, warnings
from datetime import datetime
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud

warnings.filterwarnings('ignore')

BASE_DIR     = os.path.dirname(__file__)
MODEL_DIR    = os.path.join(BASE_DIR, 'model')
PKL_SVM_L1   = os.path.join(MODEL_DIR, 'svm_level1.pkl')
PKL_SVM_L2   = os.path.join(MODEL_DIR, 'svm_level2.pkl')
PKL_TFIDF_L1 = os.path.join(MODEL_DIR, 'tfidf_level1.pkl')
PKL_TFIDF_L2 = os.path.join(MODEL_DIR, 'tfidf_level2.pkl')
PKL_INFO     = os.path.join(MODEL_DIR, 'model_info.pkl')

# ── Kamus normalisasi (sama persis dengan notebook) ───────────────────────────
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

# ── Lexicon fallback ──────────────────────────────────────────────────────────
POSITIVE_WORDS = set([
    'bagus','baik','positif','mendukung','setuju','sukses','berhasil',
    'hebat','mantap','keren','sip','top','joss','asik','suka','peduli',
    'apresiasi','salut','dukung','percaya','optimis','yakin','menyambut',
    'puas','senang','gembira','semangat','harapan','bangga','maju',
    'bersyukur','alhamdulillah','sehat','efektif','merata','terjangkau',
    'higienis','berkualitas','sejahtera','meningkat','membaik','terbaik',
    'bermanfaat','tepat','efisien',
])
NEGATIVE_WORDS = set([
    'buruk','jelek','negatif','menolak','gagal','korupsi','rugi',
    'kecewa','sedih','marah','benci','takut','khawatir','resah','kesal',
    'jengkel','muak','bohong','palsu','hoax','tipu','curang','salah',
    'masalah','keluhan','protes','tolak','kritik','ancaman','bahaya',
    'rusak','hancur','parah','susah','sulit','ribet','lambat','mahal',
    'boros','markup','koruptor','pencitraan','retorika','sia-sia','fiktif',
    'skandal','memprihatinkan','mengecewakan','basi','keracunan','nepotisme',
    'mubazir','kacau','gimmick','asal-asalan','racun','tidak','nggak',
])


def _normalize(text: str) -> str:
    words = str(text).split()
    return ' '.join(TEXT_NORMALISASI.get(w, w) for w in words)


# ── Sastrawi (lazy init) ──────────────────────────────────────────────────────
_SW_REMOVER = None
_STEMMER    = None
_SASTRAWI_READY = False


def _init_sastrawi():
    global _SW_REMOVER, _STEMMER, _SASTRAWI_READY
    if _SASTRAWI_READY:
        return
    try:
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
            StopWordRemoverFactory, ArrayDictionary)
        from Sastrawi.StopWordRemover.StopWordRemover import StopWordRemover
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

        factory   = StopWordRemoverFactory()
        base_sw   = factory.get_stop_words()
        tambahan  = [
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
            'satu','dua','tetap','masih','kemarin','besok','nanti', 'wakil', 'republik',
            'dewan'
        ]
        all_sw     = list(set(base_sw + tambahan))
        _SW_REMOVER = StopWordRemover(ArrayDictionary(all_sw))
        _STEMMER    = StemmerFactory().create_stemmer()
        _SASTRAWI_READY = True
        print('[NLP] Sastrawi siap')
    except ImportError:
        print('[NLP] PySastrawi tidak terinstall — preprocessing tanpa stemming')
        _SASTRAWI_READY = True  # jangan coba lagi


def preprocess(text: str) -> str:
    """Preprocessing identik dengan notebook v5."""
    text = str(text).lower()
    text = re.sub(r'@[A-Za-z0-9_]+', '', text)
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'\bRT\b', '', text)
    text = re.sub(r'#[A-Za-z0-9_]+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = _normalize(text)
    if _SW_REMOVER:
        text = _SW_REMOVER.remove(text)
    if _STEMMER:
        text = _STEMMER.stem(text)
    return text


def lexicon_fallback(text: str) -> str:
    tokens = set(text.lower().split())
    pos = len(tokens & POSITIVE_WORDS)
    neg = len(tokens & NEGATIVE_WORDS)
    if pos > neg:   return 'Positif'
    elif neg > pos: return 'Negatif'
    else:           return 'Netral'


# ── Model state ───────────────────────────────────────────────────────────────
MODEL = {
    'svm_l1'  : None,
    'svm_l2'  : None,
    'tfidf_l1': None,
    'tfidf_l2': None,
    'info'    : None,
    'status'  : 'not_loaded',
    'loaded_at': None,
}


def load_models():
    """Muat 4 file pkl dari folder model/."""
    _init_sastrawi()
    ok1 = ok2 = False

    for key, path, label in [
        ('svm_l1',   PKL_SVM_L1,   'svm_level1.pkl'),
        ('svm_l2',   PKL_SVM_L2,   'svm_level2.pkl'),
        ('tfidf_l1', PKL_TFIDF_L1, 'tfidf_level1.pkl'),
        ('tfidf_l2', PKL_TFIDF_L2, 'tfidf_level2.pkl'),
    ]:
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    MODEL[key] = pickle.load(f)
                size = os.path.getsize(path) / 1024
                print(f'[MODEL] OK  {label} ({size:.0f} KB)')
                if key == 'svm_l1':   ok1 = True
                if key == 'svm_l2':   ok2 = True
            except Exception as e:
                print(f'[MODEL] ERR {label}: {e}')
        else:
            print(f'[MODEL] NOT FOUND: {label}')

    if os.path.exists(PKL_INFO):
        try:
            with open(PKL_INFO, 'rb') as f:
                MODEL['info'] = pickle.load(f)
        except Exception:
            pass

    MODEL['status']    = 'ok' if ok1 and ok2 else ('partial' if ok1 else 'not_loaded')
    MODEL['loaded_at'] = datetime.now().isoformat() if ok1 else None
    print(f'[MODEL] Status: {MODEL["status"]}')
    return MODEL['status']


load_models()


def predict(texts: list) -> tuple:
    """
    Klasifikasi hierarchical:
      1. TF-IDF L1 → SVM L1 → Netral atau Opini
      2. Jika Opini → TF-IDF L2 → SVM L2 → Positif / Negatif
    Fallback ke lexicon jika model belum tersedia.
    """
    svm_l1   = MODEL['svm_l1']
    svm_l2   = MODEL['svm_l2']
    tfidf_l1 = MODEL['tfidf_l1']
    tfidf_l2 = MODEL['tfidf_l2']

    if svm_l1 is None or tfidf_l1 is None:
        preds  = [lexicon_fallback(preprocess(t)) for t in texts]
        method = ('⚠ Model PKL belum tersedia — menggunakan Lexicon-based. '
                  'Jalankan: python train_model.py --data dataset/Data_MBG_Final.csv')
        return preds, method

    clean = [preprocess(t) for t in texts]
    X_l1  = tfidf_l1.transform(clean)
    pred_l1 = svm_l1.predict(X_l1)

    results = []
    for i, (c, p1) in enumerate(zip(clean, pred_l1)):
        if p1 == 0:  # Netral
            results.append('Netral')
        elif svm_l2 is not None and tfidf_l2 is not None:
            X_l2 = tfidf_l2.transform([c])
            p2   = svm_l2.predict(X_l2)[0]
            results.append('Positif' if p2 == 1 else 'Negatif')
        else:
            results.append(lexicon_fallback(c))

    info    = MODEL['info'] or {}
    l1_acc  = info.get('level1', {}).get('accuracy', '?')
    l2_acc  = info.get('level2', {}).get('accuracy')
    trained = (info.get('trained_at') or '?')[:10]
    sastrawi = info.get('sastrawi_used', False)
    gridsearch = info.get('gridsearch_used', False)

    status_tag = 'Hierarchical SVM'
    if gridsearch:
        status_tag += ' + GridSearchCV'
    if sastrawi:
        status_tag += ' + Sastrawi'

    if MODEL['status'] == 'partial':
        method = f'{status_tag} | L1 acc: {l1_acc} | L2: lexicon fallback | trained: {trained}'
    else:
        method = f'{status_tag} | L1 acc: {l1_acc} | L2 acc: {l2_acc} | trained: {trained}'
    return results, method


# ── Visualisasi ───────────────────────────────────────────────────────────────
def make_bar_chart(counts):
    labels = ['Positif', 'Netral', 'Negatif']
    values = [counts.get(l, 0) for l in labels]
    colors = ['#12B76A', '#0EA5E9', '#F04438']

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#F7F8FC')
    bars  = ax.barh(labels, values, color=colors, height=0.5, zorder=3)
    max_v = max(values) if max(values) > 0 else 10
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + max_v * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:,}', va='center', color='#344054', fontsize=12, fontweight='600')
    ax.set_xlabel('Jumlah Tweet', color='#667085', fontsize=10)
    ax.set_title('Distribusi Sentimen', color='#101828', fontsize=13, fontweight='bold', pad=14)
    ax.tick_params(colors='#344054', labelsize=11)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    for sp in ['bottom', 'left']:
        ax.spines[sp].set_color('#E4E7EF')
    ax.grid(axis='x', color='#E4E7EF', linestyle='--', alpha=0.8, zorder=0)
    ax.set_xlim(0, max_v * 1.18)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='#FFFFFF')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close()
    return b64


def make_wordcloud(texts_by_label):
    configs = {
        'Positif': {'bg': '#ECFDF5', 'colormap': 'Greens'},
        'Netral':  {'bg': '#E0F4FE', 'colormap': 'Blues'},
        'Negatif': {'bg': '#FEF3F2', 'colormap': 'Reds'},
    }
    blocked = {'makan','bergizi','gratis','badan','gizi','nasional','program','prabowo','siang'}
    images  = {}
    for label, texts in texts_by_label.items():
        combined = ' '.join([preprocess(t) for t in texts])
        if not combined.strip():
            continue
        cfg = configs.get(label, {'bg': '#F7F8FC', 'colormap': 'viridis'})
        wc  = WordCloud(
            width=600, height=280,
            background_color=cfg['bg'],
            colormap=cfg['colormap'],
            max_words=80,
            stopwords=blocked,
            prefer_horizontal=0.8,
            collocations=False,
        ).generate(combined)
        fig, ax = plt.subplots(figsize=(6, 2.8))
        fig.patch.set_facecolor(cfg['bg'])
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        plt.tight_layout(pad=0)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=130, bbox_inches='tight', facecolor=cfg['bg'])
        buf.seek(0)
        images[label] = base64.b64encode(buf.read()).decode()
        plt.close()
    return images


# ── Flask App ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024


@app.route('/')
def index():
    return render_template('index.html', model_status=MODEL['status'])


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diunggah.'}), 400
    f = request.files['file']
    if not f.filename.lower().endswith('.csv'):
        return jsonify({'error': 'Hanya file .csv yang didukung.'}), 400
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({'error': f'Gagal membaca CSV: {e}'}), 400
    if 'full_text' not in df.columns:
        return jsonify({'error': 'Kolom "full_text" tidak ditemukan dalam CSV.'}), 400

    df    = df.dropna(subset=['full_text']).copy()
    texts = df['full_text'].astype(str).tolist()
    if not texts:
        return jsonify({'error': 'File CSV tidak memiliki data yang valid.'}), 400

    predictions, method = predict(texts)
    df['sentiment'] = predictions
    counts = Counter(predictions)
    total  = len(predictions)
    samples = {
        cls: df[df['sentiment'] == cls]['full_text'].head(5).tolist()
        for cls in ['Positif', 'Netral', 'Negatif']
    }
    return jsonify({
        'method'      : method,
        'model_status': MODEL['status'],
        'total'       : total,
        'counts'      : dict(counts),
        'percentages' : {k: round(v / total * 100, 1) for k, v in counts.items()},
        'bar_chart'   : make_bar_chart(counts),
        'wordclouds'  : make_wordcloud({
            cls: df[df['sentiment'] == cls]['full_text'].tolist()
            for cls in ['Positif', 'Netral', 'Negatif'] if cls in counts
        }),
        'samples': samples,
    })


@app.route('/model-info')
def model_info():
    info = MODEL['info'] or {}
    return jsonify({
        'status'     : MODEL['status'],
        'loaded_at'  : MODEL['loaded_at'],
        'pkl_level1' : os.path.exists(PKL_SVM_L1),
        'pkl_level2' : os.path.exists(PKL_SVM_L2),
        'trained_at' : info.get('trained_at'),
        'total_data' : info.get('total_data'),
        'label_dist' : info.get('label_distribution'),
        'level1_acc' : info.get('level1', {}).get('accuracy'),
        'level2_acc' : info.get('level2', {}).get('accuracy'),
        'gridsearch' : info.get('gridsearch_used'),
        'sastrawi'   : info.get('sastrawi_used'),
    })


@app.route('/reload-model', methods=['POST'])
def reload_model():
    status = load_models()
    return jsonify({'status': status, 'loaded_at': MODEL['loaded_at']})


if __name__ == '__main__':
    app.run(debug=True, port=9999)
