from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title='Maternal Health Risk', page_icon='🤍', layout='wide')
BASE = Path(__file__).parent
@st.cache_data
def dataset():
    return pd.read_csv(BASE / 'maternal_clean.csv')
@st.cache_resource
def load_model():
    return joblib.load(BASE / 'maternal_model_final.pkl')

df = dataset()
st.sidebar.title('Maternal Health Risk')
st.sidebar.caption('Kelompok 4 · Niken & Chitra')
page = st.sidebar.radio('Navigasi', ['Beranda', 'Informasi Dataset', 'Prediksi Risiko', 'Evaluasi Model'])
st.sidebar.warning('Prototipe akademik, bukan alat diagnosis atau pengganti tenaga kesehatan.')
if page == 'Beranda':
    st.title('Maternal Health Risk')
    st.subheader('Klasifikasi risiko kesehatan ibu berbasis AI')
    st.write('Proyek mata kuliah Kecerdasan Buatan untuk Kesehatan. Random Forest mempelajari enam variabel untuk mengklasifikasikan label risiko pada dataset UCI.')
    a,b,c=st.columns(3)
    a.metric('Data bersih',len(df)); b.metric('Fitur',6); c.metric('Akurasi data uji','70,33%')
    st.info('Pilih menu di sebelah kiri untuk mempelajari dataset, mencoba contoh sintetis, dan melihat evaluasi.')
elif page == 'Informasi Dataset':
    st.title('Informasi Dataset')
    st.markdown('[Sumber: UCI Maternal Health Risk](https://archive.ics.uci.edu/dataset/863/maternal+health+risk)')
    st.write('Data setelah penghapusan baris duplikat dan kosong: 452 baris. Target: RiskLevel.')
    st.dataframe(df, width='stretch')
    st.bar_chart(df.RiskLevel.value_counts())
    st.dataframe(pd.DataFrame({'Variabel':['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate'],'Keterangan':['Usia (tahun)','Tekanan sistolik (mmHg)','Tekanan diastolik (mmHg)','Gula darah (mmol/L)','Suhu (°F pada dataset asli; input aplikasi °C)','Detak jantung (bpm)']}),hide_index=True)
    st.warning('Dataset memiliki nilai ekstrem, termasuk detak jantung 7 bpm. Validitas klinis data belum diverifikasi.')
elif page == 'Prediksi Risiko':
    st.title('Simulasi klasifikasi risiko')
    st.caption('Simulasi akademik menggunakan contoh data, bukan pemeriksaan medis.')
    with st.form('simulasi'):
        a,b=st.columns(2)
        age=a.number_input('Usia (tahun)',10,70,25)
        sys=a.number_input('Tekanan sistolik (mmHg)',70,160,120)
        dia=a.number_input('Tekanan diastolik (mmHg)',49,100,80)
        bs=b.number_input('Gula darah (mmol/L)',6.0,19.0,7.5,0.1)
        temp_c=b.number_input('Suhu (°C)',36.67,39.44,36.67,0.01)
        hr=b.number_input('Detak jantung (bpm)',40,90,76)
        submit=st.form_submit_button('Jalankan simulasi',type='primary')
    if submit:
        if dia >= sys:
            st.error('Untuk simulasi ini, sistolik harus lebih tinggi daripada diastolik.')
        else:
            x=pd.DataFrame([[age,sys,dia,bs,temp_c * 9/5 + 32,hr]],columns=['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate'])
            pred=load_model().predict(x)[0]
            st.subheader('Label prediksi model')
            st.write({'low risk':'Low Risk (rendah)','mid risk':'Mid Risk (sedang)','high risk':'High Risk (tinggi)'}.get(pred,pred))
            st.caption('Hasil simulasi, bukan diagnosis medis.')
else:
    st.title('Evaluasi Model')
    st.write('Random Forest; pembagian data 80:20 secara stratifikasi; GridSearchCV dengan 5-fold dan F1 macro pada data latih.')
    a,b,c=st.columns(3); a.metric('Akurasi awal','56,04%'); b.metric('Akurasi optimasi','70,33%'); c.metric('Data uji',91)
    st.dataframe(pd.DataFrame({'Precision':[.89,.69,.44],'Recall':[.70,.94,.19],'F1-score':[.78,.79,.27]},index=['High risk','Low risk','Mid risk']))
    st.subheader('Confusion matrix')
    st.caption('Baris = aktual; kolom = prediksi. Hasil dari notebook kelompok.')
    labels=['High risk','Low risk','Mid risk']
    st.dataframe(pd.DataFrame([[16,5,2],[0,44,3],[2,15,4]],index=labels,columns=labels).style.background_gradient(cmap='Blues',axis=None))
    st.warning('Recall risiko sedang hanya 19%; lima data risiko tinggi diprediksi rendah. Data terbatas dan belum ada validasi eksternal. Tidak untuk keputusan medis.')
