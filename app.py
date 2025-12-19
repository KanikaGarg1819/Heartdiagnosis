import numpy as np
import pickle
import streamlit as st
loaded_model=pickle.load(open('trained_model1.sav','rb'))

def heart_diagnose(input_data):
    input_data_as_numpy_array=np.asarray(input_data)
    input_data_reshaped=input_data_as_numpy_array.reshape(1,-1)
    prediction=loaded_model.predict(input_data_reshaped)
    print(prediction)
    if prediction[0] == 0:
     return "No Heart Disease"
    else:
     return "Heart Disease Detected"


def main():
    st.title("Heart dignosis Prediction")
    age=st.text_input('tell about your age')
    sex=st.text_input('sex')
    cp=st.text_input('cp')
    trestbps=st.text_input('trestbps')
    chol=st.text_input('cholestrol')
    fbs=st.text_input('fbs')
    restecg=st.text_input('restecg')
    thalach=st.text_input('thalach')
    exang=st.text_input('exang')
    oldpeak=st.text_input('oldpeak')
    slope=st.text_input('slope')
    ca=st.text_input('ca')
    thal=st.text_input('thal')

    diagnosis=''
    if st.button('Test Result'):
        diagnosis=heart_diagnose([float(age), float(sex), float(cp), float(trestbps), float(chol),
                float(fbs), float(restecg), float(thalach), float(exang),
                float(oldpeak), float(slope), float(ca), float(thal)])
        st.success(diagnosis)
        

if __name__==('__main__'):
    main()
