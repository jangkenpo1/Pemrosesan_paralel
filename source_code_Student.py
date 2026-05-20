from mpi4py import MPI
import pandas as pd
import time

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

X_latih = None
y_latih = None
X_uji   = None
Y_uji   = None

# =========================================
# JUMLAH DATA YANG INGIN DIGUNAKAN
# =========================================
JUMLAH_DATA = 400000
# ubah menjadi:
# 500000
# 600000
# 700000
# 800000

if rank == 0:

    # Ambil hanya sejumlah data yang diinginkan
    data_latih = pd.read_csv(
        'student_performance_Latih.csv',
        sep=';'
    ).head(JUMLAH_DATA)

    data_uji = pd.read_csv(
        'student_performance_Uji.csv',
        sep=';'
    )

    fitur = [
        'weekly_self_study_hours',
        'attendance_percentage',
        'class_participation'
    ]

    X_latih_raw = data_latih[fitur].values
    y_latih     = data_latih['grade'].values

    X_min = X_latih_raw.min(axis=0)
    X_max = X_latih_raw.max(axis=0)

    X_latih = (X_latih_raw - X_min) / (X_max - X_min)

    X_uji_raw  = data_uji[fitur].values
    X_uji_full = (X_uji_raw - X_min) / (X_max - X_min)

    y_uji_full = data_uji['grade'].values

    chunk_size = len(X_uji_full) // size

    X_uji = []
    Y_uji = []

    for i in range(size):
        start = i * chunk_size
        end = len(X_uji_full) if i == size - 1 else (i + 1) * chunk_size

        X_uji.append(X_uji_full[start:end])
        Y_uji.append(y_uji_full[start:end])

# BROADCAST
X_latih = comm.bcast(X_latih, root=0)
y_latih = comm.bcast(y_latih, root=0)

X_uji_lokal = comm.scatter(X_uji, root=0)
y_uji_lokal = comm.scatter(Y_uji, root=0)

# ======================
# FUNGSI KNN
# ======================

def hitung_jarak_euclidean(titik_baru, titik_latih):
    total_kuadrat = 0

    for i in range(len(titik_baru)):
        selisih = titik_baru[i] - titik_latih[i]
        total_kuadrat += selisih ** 2

    return total_kuadrat ** 0.5

def knn_klasifikasi(X_latih, y_latih, titik_baru, k):

    jarak_dan_label = []

    for i in range(len(X_latih)):
        jarak = hitung_jarak_euclidean(
            titik_baru,
            X_latih[i]
        )

        label = y_latih[i]

        jarak_dan_label.append((jarak, label))

    jarak_dan_label.sort(key=lambda x: x[0])

    k_tetangga = jarak_dan_label[:k]

    frekuensi_label = {}

    for tetangga in k_tetangga:

        label_tetangga = tetangga[1]

        if label_tetangga in frekuensi_label:
            frekuensi_label[label_tetangga] += 1
        else:
            frekuensi_label[label_tetangga] = 1

    prediksi_final = None
    suara_maksimal = 0

    for label, jumlah_suara in frekuensi_label.items():

        if jumlah_suara > suara_maksimal:
            suara_maksimal = jumlah_suara
            prediksi_final = label

    return prediksi_final

# ======================
# EKSEKUSI PARALEL
# ======================

K = 4
benar_lokal = 0
jumlah_data_lokal = len(X_uji_lokal)

comm.Barrier()
start_time = time.time()

for i in range(jumlah_data_lokal):

    titik_baru = X_uji_lokal[i]
    label_asli = y_uji_lokal[i]

    tebakan = knn_klasifikasi(
        X_latih,
        y_latih,
        titik_baru,
        K
    )

    if tebakan == label_asli:
        benar_lokal += 1

# REDUCE
total_benar = comm.reduce(
    benar_lokal,
    op=MPI.SUM,
    root=0
)

total_diuji = comm.reduce(
    jumlah_data_lokal,
    op=MPI.SUM,
    root=0
)

if rank == 0:

    end_time = time.time()

    akurasi = (total_benar / total_diuji) * 100

    waktu_eksekusi = end_time - start_time

    print("\nHASIL EVALUASI KNN PARALEL :")
    print(f"Jumlah Dataset     : {JUMLAH_DATA}")
    print(f"Nilai K             : {K}")
    print(f"Core (N)            : {size}")
    print(f"Total Data Latih    : {len(X_latih)}")
    print(f"Total Data Diuji    : {total_diuji}")
    print(f"Total Tebakan Benar : {total_benar}")
    print(f"Akurasi             : {akurasi:.2f}%")
    print(f"Waktu Eksekusi      : {waktu_eksekusi:.2f} detik")