# ♟️ Rekomendasi Chess Opening Menggunakan Heterogeneous GraphSAGE

## Deskripsi Proyek
Proyek ini bertujuan membangun sistem rekomendasi *chess opening* berdasarkan histori pertandingan pemain dari Chess.com. Sistem menggunakan **Knowledge Graph** dan **Heterogeneous GraphSAGE** untuk mempelajari hubungan antara pemain dan opening, kemudian menghasilkan rekomendasi opening yang sesuai dengan pola permainan pemain.

## Metode
Model menggunakan pendekatan **Link Prediction** dengan tahapan:
1. **Data Preprocessing** – Membersihkan dan mengolah histori pertandingan Chess.com.
2. **Graph Construction** – Membangun graf heterogen dengan dua jenis node, yaitu Player dan Opening.
3. **Feature Extraction** – Membentuk fitur untuk node Player dan Opening.
4. **Model Training** – Menggunakan Heterogeneous GraphSAGE dengan dua layer, BPR Loss, dan Negative Sampling.
5. **Recommendation** – Menghitung skor kecocokan pemain dengan opening menggunakan Color-Aware Edge Scoring Decoder.

## Dataset
Dataset diperoleh melalui proses scraping histori pertandingan dari Chess.com dan disimpan dalam format CSV (`games.csv`) dan (`games_player.csv`).

## Teknologi
- Python
- PyTorch
- PyTorch Geometric
- Pandas
- Scikit-learn
- Heterogeneous GraphSAGE

## Evaluasi
Performa model dievaluasi menggunakan:
- HitRate@5 dan HitRate@10
- Recall@5 dan Recall@10
- NDCG@10
- AUC

Model juga dibandingkan dengan Random Baseline dan Popularity Baseline.

## Output
Sistem menghasilkan **Top-5 rekomendasi Chess Opening** berdasarkan skor kecocokan pemain dengan opening, dengan mempertimbangkan warna bidak (putih atau hitam).

## Jenis Permasalahan
**Node Prediction – Graph Neural Network (GNN)**
