from flask import Flask, request, jsonify, render_template
from flask_socketio import SocketIO, emit
import joblib
import re

# =====================================================================
# 1. INISIALISASI FLASK & SOCKETIO
# =====================================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'skripsi_rahasia_123'
socketio = SocketIO(app, cors_allowed_origins="*")

# =====================================================================
# 2. ROUTE UNTUK HALAMAN WEB
# =====================================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    # Masukkan hasil evaluasi terbaik dari Google Colab di sini
    model_info = {
        "algorithm": "Random Forest (Pipeline Optimized)",
        "accuracy": "84.15%" # Menggunakan F1-Score dari eksperimen final
    }
    return render_template('dashboard.html', model_info=model_info)

# =====================================================================
# 3. LOAD MODEL & VECTORIZER (Pastikan file .pkl sudah yang terbaru)
# =====================================================================
try:
    model = joblib.load('model_svm_logcat.pkl')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    print("✅ AI Model 'Normal Filter' Berhasil Dimuat!")
except Exception as e:
    print(f"❌ Gagal memuat model: {e}")

# =====================================================================
# 4. FUNGSI PREPROCESSING
# =====================================================================
def clean_text(text):
    text = str(text)
    # Pisahkan kata yang menggunakan CamelCase (misal: SocketTimeoutException -> Socket Timeout Exception)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    
    text = text.lower()
    
    # Hapus format tanggal, jam, PID, TID, dan level log
    text = re.sub(r'\d{2}-\d{2}\s\d{2}:\d{2}:\d{2}\.\d{3}\s+\d+\s+\d+\s+[a-z]\s+', ' ', text)
    # Hapus sisa-sisa angka yang berdiri sendiri
    text = re.sub(r'\b\d+\b', ' ', text)
    # Hapus karakter aneh/simbol, sisakan huruf, titik (.), dan spasi
    text = re.sub(r'[^a-z. ]', ' ', text)
    # Hilangkan spasi ganda
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# =====================================================================
# 5. FUNGSI REKOMENDASI (Disesuaikan dengan Label Colab Mas Faiz)
# =====================================================================
def get_recommendation(label):
    recommendations = {
        'crash': "Aplikasi berhenti mendadak. Periksa Stacktrace pada kode Java/Kotlin Anda.",
        'anr': "Ada proses berat di Main Thread. Gunakan Coroutines atau Background Thread.",
        'memory_leak': "Kebocoran memori. Pastikan Context atau database cursor sudah ditutup.",
        'permission_denial': "Izin ditolak! Tambahkan deklarasi permission di AndroidManifest.xml.",
        'network_error': "Masalah koneksi. Cek koneksi server atau status internet perangkat.",
        'battery_low': "Status baterai rendah, sistem mungkin membatasi performa aplikasi.",
        'lag': "Frame drop terdeteksi. Optimasi loop atau ukuran gambar di UI.",
        'thread_error': "Masalah sinkronisasi thread. Gunakan runOnUiThread() untuk update UI.",
        'media_error': "Format file media tidak didukung atau file corrupt.",
        'usage_stats': "Log informasi penggunaan sistem standar."
    }
    return recommendations.get(label, "Analisis manual diperlukan untuk log ini.")

# =====================================================================
# 6. ENDPOINT API (Filter AI Terpasang di Sini)
# =====================================================================
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    raw_log = data.get('log_text', '')

    if not raw_log:
        return jsonify({"status": "error", "message": "Log kosong"}), 400

    # A. Proses Data Menggunakan AI
    cleaned = clean_text(raw_log)
    vector = tfidf.transform([cleaned])
    prediction = str(model.predict(vector)[0])

    # -----------------------------------------------------------------
    # LOGIKA PENYARING (FILTER NORMAL):
    # Jika AI menebak ini log "normal", hentikan di sini dan jangan kirim ke Web.
    # -----------------------------------------------------------------
    if prediction == "normal":
        return jsonify({
            "status": "ignored", 
            "category": "normal",
            "message": "Log normal tidak dikirim ke dashboard"
        }), 200

    # B. Jika Terdeteksi Bug, Ambil Rekomendasi
    solusi = get_recommendation(prediction)

    # C. Bungkus Hasil untuk Web Dashboard
    payload_web = {
        "timestamp": data.get('timestamp', 'Baru saja'),
        "package_name": data.get('package_name', 'Android App'),
        "category": prediction,
        "recommendation": solusi,
        "log_text": raw_log 
    }

    # D. Siarkan secara Real-Time hanya log yang bersifat BUG/ERROR
    socketio.emit('new_exception', payload_web)

    # E. Respon balik ke Plugin Android Studio
    return jsonify({
        "status": "success",
        "category": prediction,
        "recommendation": solusi
    })

# =====================================================================
# 7. WEBSOCKET EVENT HANDLERS
# =====================================================================
@socketio.on('connect')
def handle_connect():
    print("🌐 Dashboard Web Terhubung!")

@socketio.on('disconnect')
def handle_disconnect():
    print("❌ Dashboard Web Terputus.")

# =====================================================================
# 8. JALANKAN SERVER
# =====================================================================
if __name__ == '__main__':
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)