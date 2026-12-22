import os
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from core import history, run_experiment, save_experiment
from mri import load_volume, get_slice, display_image, read_uploaded_nifti
from longitudinal import validate_visits, summaries

PUBLIC_DEMO = os.environ.get('NEUROPROGRESS_PUBLIC_DEMO') == '1'

st.set_page_config(page_title='NeuroProgress AI | Imaging workspace', page_icon='◈', layout='wide')
st.markdown('''<style>
.stApp {background:#f4f7f2;color:#1d392f} [data-testid="stSidebar"] {background:#274d3e;border-right:1px solid #c9dacf} [data-testid="stSidebar"] * {color:#eef7f1!important}
.block-container {max-width:1500px;padding-top:4rem;padding-bottom:3rem}
h1,h2,h3 {color:#173a2b!important;letter-spacing:-.025em} h1 {font-size:2.3rem!important;font-weight:650!important} h2 {font-size:1.35rem!important}
.eyebrow {font-size:.69rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:#527d66;margin-bottom:.45rem}
.sub {color:#506c5c;font-size:.95rem;line-height:1.6;max-width:850px}
.banner {background:#e4eee5;border:1px solid #c6d9c9;border-left:3px solid #54886b;border-radius:6px;color:#274b38;padding:.85rem 1rem;font-size:.86rem;line-height:1.55}
.panel {background:#ffffff;border:1px solid #d8e4d8;border-radius:8px;padding:1rem 1.15rem;margin-bottom:.7rem}
.panel h3 {margin:0 0 .5rem;font-size:1rem!important} .muted {color:#526d5c;font-size:.83rem;line-height:1.55}
.pill {display:inline-block;color:#d9f1df;background:#3c6a50;border:1px solid #67927a;border-radius:20px;padding:.28rem .65rem;font-size:.69rem;letter-spacing:.06em}
[data-testid="stMetric"] {background:#ffffff;border:1px solid #d8e4d8;border-radius:8px;padding:.9rem} [data-testid="stMetricLabel"] {color:#526d5c} [data-testid="stMetricValue"] {color:#173a2b}
.stButton button[kind="primary"] {background:#497e5d;color:#ffffff;border:0;font-weight:700}
[data-testid="stCaptionContainer"] {color:#526d5c}
</style>''', unsafe_allow_html=True)

@st.cache_data
def template(): return load_volume()

def heading(kicker,title,description):
    st.markdown(f'<div class="eyebrow">{kicker}</div>',unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="sub">{description}</p>',unsafe_allow_html=True)

def graph_style(chart):
    return chart.configure_view(stroke=None).configure(background='#ffffff').configure_axis(labelColor='#506a59',titleColor='#294b38',gridColor='#d8e4d8',domain=False).configure_legend(labelColor='#506a59',titleColor='#294b38')

with st.sidebar:
    st.markdown('## ◈ NeuroProgress')
    st.caption('IMAGING RESEARCH WORKSPACE')
    st.markdown('---')
    page=st.radio('Navigation',['Longitudinal research','Imaging workspace','Image processing','Neural network lab','SQL experiment log','Research notes'],label_visibility='collapsed')
    st.markdown('---')
    st.markdown('<span class="pill">EDUCATIONAL PROTOTYPE</span>',unsafe_allow_html=True)
    st.caption('Public demonstration · File uploads disabled' if PUBLIC_DEMO else 'Research illustration and technical exploration. No clinical use.')

if page == 'Longitudinal research':
    heading('Longitudinal research / bring authorized data','Follow changes over time','Explore repeated cognitive measurements from a research cohort, organized by participant and visit. This workspace does not provide clinical predictions or diagnosis.')
    if PUBLIC_DEMO:
        st.markdown('<div class="banner"><b>Public demonstration.</b> File uploads are disabled in this online version. Do not share personal, clinical or research data here.</div>', unsafe_allow_html=True)
        st.markdown('### A research workflow for authorized data')
        st.write('The local version can visualize cognitive observations over time and compare two separately supplied NIfTI images. No datasets are included in this public demonstration.')
        st.info('No brain MRI prediction model, automated image registration, longitudinal imaging analysis or clinical validation is included.')
        st.markdown('### Research safeguards')
        st.write('Use authorized data in a suitable private environment. Keep visits from each participant in the same data partition and define the study outcome before modeling.')
    else:
        st.markdown('<div class="banner"><b>Research use only.</b> Upload only data you are authorized to process. Use a private, access-controlled local environment and pseudonymous study IDs; this prototype is not secured for real patient records or public hosting.</div>',unsafe_allow_html=True)
        st.write('')
        left,right=st.columns([1.4,1])
        with left:
            st.markdown('### 01 / Load longitudinal measurements')
            st.write('Provide a CSV with one row per participant, visit and measure. Use time elapsed from baseline in months; keep different cognitive measures separate.')
            with st.expander('Required CSV format'):
                st.code('subject_id,visit_month,measure,score',language='text')
                st.caption('Headers only: no sample patient records are included. For each row supply a pseudonymous ID, non-negative elapsed month, assessment name and numeric score. Do not include names, dates of birth or other direct identifiers. A single measure must use a consistent version and scoring convention.')
            upload=st.file_uploader('Upload authorized CSV',type=['csv'],help='CSV limit: 10 MB. Files are handled in session memory and are not saved to the experiment database.')
        with right:
            st.markdown('<div class="panel"><div class="eyebrow">Study design</div><h3>Data before prediction</h3><div class="muted">A valid prediction study requires a defined outcome, timing, participant-level splits and independent evaluation. No Alzheimer’s model has been trained here.</div></div>',unsafe_allow_html=True)
            st.markdown('<div class="panel"><div class="eyebrow">In this workspace</div><h3>What can be explored</h3><div class="muted">Inspect individual trajectories and calculate cohort summaries with an in-memory SQL query. Compare two separately supplied NIfTI scans. Image-derived features and automated record linkage are not implemented.</div></div>',unsafe_allow_html=True)
        if upload is not None:
            try:
                if upload.size > 10 * 1024 * 1024:
                    raise ValueError('CSV exceeds the 10 MB limit.')
                visits=validate_visits(pd.read_csv(upload, dtype={'subject_id':str,'measure':str}))
                st.markdown('### 02 / Explore trajectories')
                measures=sorted(visits.measure.unique().tolist())
                selected=st.selectbox('Cognitive measure',measures)
                subset=visits[visits.measure==selected]
                participant=st.selectbox('Pseudonymous participant',sorted(subset.subject_id.unique().tolist()))
                person=subset[subset.subject_id==participant].sort_values('visit_month')
                a,b,c=st.columns(3)
                a.metric('Participants',int(subset.subject_id.nunique()))
                b.metric('Recorded observations',len(subset))
                c.metric('Selected participant visits',len(person))
                st.caption('Observed scores only. A line connects recorded visits; it is not a forecast. The meaning and direction of change depend on the instrument and its version.')
                plot=alt.Chart(person).mark_line(point=alt.OverlayMarkDef(size=100),color='#4b826d',strokeWidth=3).encode(x=alt.X('visit_month:Q',title='Months since baseline'),y=alt.Y('score:Q',title=f'{selected} score',scale=alt.Scale(zero=False)),tooltip=['visit_month','score']).properties(height=280)
                st.altair_chart(graph_style(plot),use_container_width=True)
                st.dataframe(person[['visit_month','measure','score']],hide_index=True,use_container_width=True)
                st.markdown('### 03 / Cohort summary with SQL')
                st.dataframe(summaries(visits),hide_index=True,use_container_width=True)
                with st.expander('See the query'):
                    st.code('''SELECT measure, COUNT(*) AS observations,
           COUNT(DISTINCT subject_id) AS participants,
           MIN(visit_month) AS first_month, MAX(visit_month) AS last_month
    FROM visits GROUP BY measure ORDER BY measure;''',language='sql')
                st.caption('The cohort table is queried in a temporary in-memory SQLite database; no uploaded rows are written to the local experiment ledger.')
                st.markdown('### 04 / Compare research images')
                st.caption('Optional: select two visits above and provide their authorized NIfTI-1 scans below (up to 40 MB per file). You are responsible for verifying that both files belong to the selected participant and visits. Uploads remain in memory and are not linked or saved.')
                months=sorted(person.visit_month.tolist())
                if len(months) < 2:
                    st.info('At least two recorded visits are needed to select a longitudinal comparison.')
                else:
                    one,two=st.columns(2)
                    with one:
                        month_a=st.selectbox('First visit month',months,index=0,key='month_a')
                        file_a=st.file_uploader('First visit NIfTI (.nii or .nii.gz)',type=['nii','gz'],key='mri_a')
                    with two:
                        month_b=st.selectbox('Second visit month',months,index=len(months)-1,key='month_b')
                        file_b=st.file_uploader('Second visit NIfTI (.nii or .nii.gz)',type=['nii','gz'],key='mri_b')
                    if file_a is not None and file_b is not None:
                        if month_a == month_b:
                            st.warning('Choose two different visits.')
                        else:
                            try:
                                scan_a=read_uploaded_nifti(file_a.getvalue(),file_a.name)
                                scan_b=read_uploaded_nifti(file_b.getvalue(),file_b.name)
                                image_plane=st.selectbox('Comparison plane',['Axial','Coronal','Sagittal'],key='comparison_plane')
                                axis={'Sagittal':0,'Coronal':1,'Axial':2}[image_plane]
                                fraction=st.slider('Relative slice position (%)',0,100,50,key='comparison_slice')/100
                                ia=round((scan_a.shape[axis]-1)*fraction)
                                ib=round((scan_b.shape[axis]-1)*fraction)
                                ca,cb=st.columns(2)
                                with ca: st.image(display_image(get_slice(scan_a,image_plane,ia)),caption=f'Visit {month_a:g} months · voxel slice {ia}',use_container_width=True)
                                with cb: st.image(display_image(get_slice(scan_b,image_plane,ib)),caption=f'Visit {month_b:g} months · voxel slice {ib}',use_container_width=True)
                                st.warning('Visual comparison only. The scans are not registered, and the same relative slice position may represent different anatomy. Contrast is normalized independently. Do not infer atrophy or progression from these images.')
                            except Exception as exc:
                                st.error(f'Could not load NIfTI-1 images: {exc}')

            except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
                st.error(f'Cannot use this file: {exc}')
        else:
            st.info('No dataset loaded. Once you have authorized research data, upload a CSV in the format above to explore actual observations.')

elif page == 'Imaging workspace':
    heading('Imaging workspace  /  MNI152 reference','Explore the brain in three planes','A working viewer for a real T1-weighted MRI-derived reference template. Navigate through the volume and inspect its structure from three perspectives.')
    st.markdown('<div class="banner"><b>Reference template, not a patient scan.</b> MNI152 is an anatomical reference derived from MRI data. No diagnosis, disease risk, patient record or clinical interpretation is provided.</div>',unsafe_allow_html=True)
    volume, spacing=template()
    st.write('')
    a,b,c=st.columns(3)
    a.metric('Reference','MNI152 T1')
    b.metric('Voxel spacing',f'{spacing[0]:g} mm')
    c.metric('Purpose','Research')
    st.caption(f'Volume dimensions: {volume.shape[0]} × {volume.shape[1]} × {volume.shape[2]} voxels · Display normalized for visualization')
    st.markdown('### Anatomical planes')
    axial_col,coronal_col,sagittal_col=st.columns(3,gap='medium')
    with axial_col:
        st.markdown('#### Axial')
        axial=st.slider('Axial slice',0,volume.shape[2]-1,volume.shape[2]//2,key='axial')
        st.image(display_image(get_slice(volume,'Axial',axial)),use_container_width=True,caption=f'Voxel slice {axial} / {volume.shape[2]-1}')
    with coronal_col:
        st.markdown('#### Coronal')
        coronal=st.slider('Coronal slice',0,volume.shape[1]-1,volume.shape[1]//2,key='coronal')
        st.image(display_image(get_slice(volume,'Coronal',coronal)),use_container_width=True,caption=f'Voxel slice {coronal} / {volume.shape[1]-1}')
    with sagittal_col:
        st.markdown('#### Sagittal')
        sagittal=st.slider('Sagittal slice',0,volume.shape[0]-1,volume.shape[0]//2,key='sagittal')
        st.image(display_image(get_slice(volume,'Sagittal',sagittal)),use_container_width=True,caption=f'Voxel slice {sagittal} / {volume.shape[0]-1}')
    st.caption('Images are derived from a population reference template, not a live patient. Orientation markers and clinical measurement tools are not implemented.')
elif page == 'Image processing':
    heading('Computer vision  /  transparent processing','Inspect the image signal','Compare a reference slice with optional Gaussian smoothing and examine the underlying intensity distribution. These operations do not detect disease.')
    vol,_=template()
    plane=st.selectbox('Anatomical plane',['Axial','Coronal','Sagittal'])
    axis={'Sagittal':0,'Coronal':1,'Axial':2}[plane]
    index=st.slider('Slice index',0,vol.shape[axis]-1,vol.shape[axis]//2)
    sigma=st.slider('Gaussian smoothing σ (pixels)',0.0,3.0,1.0,0.25)
    raw=get_slice(vol,plane,index)
    l,r=st.columns(2)
    with l:
        st.markdown('#### Reference slice')
        st.image(display_image(raw),use_container_width=True,caption='Display normalized to the 99th percentile of positive pixel values.')
    with r:
        st.markdown('#### Smoothed slice')
        st.image(display_image(raw,smoothing=sigma),use_container_width=True,caption=f'Gaussian filter σ = {sigma:g} pixels; separately normalized for display.')
    values=raw[raw>0]
    counts,edges=np.histogram(values,bins=40)
    frame=pd.DataFrame({'Intensity':(edges[:-1]+edges[1:])/2,'Pixels':counts})
    st.markdown('### Distribution of original intensities')
    chart=alt.Chart(frame).mark_bar(color='#54886b').encode(x=alt.X('Intensity:Q',title='Template intensity (arbitrary units)'),y=alt.Y('Pixels:Q',title='Number of pixels'),tooltip=[alt.Tooltip('Intensity:Q',format='.3f'),'Pixels:Q']).properties(height=240)
    st.altair_chart(graph_style(chart),use_container_width=True)
    st.caption('Histogram excludes zero-valued background. These are image intensities, not tissue volumes, biomarkers or clinical measurements. Smoothing and display scaling can alter appearance.')
elif page == 'Neural network lab':
    heading('Machine learning  /  separate demonstration','A neural network in practice','This independent experiment classifies handwritten digits. It is not trained on MRI and has no connection to Alzheimer’s prediction.')
    st.markdown('<div class="banner">The image viewer uses MNI152; the model below uses the scikit-learn digits dataset. The two datasets and workflows are separate.</div>',unsafe_allow_html=True)
    st.write('')
    a,b,c=st.columns(3); a.metric('Input','64 pixel features'); b.metric('Hidden layer','64 neurons'); c.metric('Output','10 digit classes')
    if st.button('Train digit model',type='primary'):
        with st.spinner('Training and evaluating…'):
            st.session_state['result']=run_experiment()
            if not PUBLIC_DEMO:
                save_experiment(st.session_state['result'])
    if 'result' in st.session_state:
        r=st.session_state['result']; st.write('')
        a,b,c,d=st.columns(4); a.metric('Test accuracy',f"{r['accuracy']:.1%}"); b.metric('Macro F1',f"{r['macro_f1']:.3f}"); c.metric('Train images',r['train_size']); d.metric('Test images',r['test_size'])
        st.caption('Computed from this run. Fixed seed, image-level split. No patient-level validation is possible with this dataset.')
        st.markdown('### Confusion matrix')
        data=pd.DataFrame([{'Actual':str(i),'Predicted':str(j),'Count':int(r['matrix'][i,j])} for i in range(10) for j in range(10)])
        base=alt.Chart(data).encode(x=alt.X('Predicted:N',sort=list('0123456789'),axis=alt.Axis(labelAngle=0)),y=alt.Y('Actual:N',sort=list('0123456789')))
        rect=base.mark_rect(stroke='#ffffff',strokeWidth=2).encode(color=alt.Color('Count:Q',scale=alt.Scale(range=['#e6eee7','#4d8b6b'])),tooltip=['Actual','Predicted','Count'])
        labels=base.mark_text(color='#1d392f').encode(text='Count:Q')
        st.altair_chart(graph_style((rect+labels).properties(height=350)),use_container_width=True)
        st.markdown('### Training loss')
        curve=pd.DataFrame({'Iteration':range(1,len(r['loss_curve'])+1),'Loss':r['loss_curve']})
        chart=alt.Chart(curve).mark_line(color='#688e68',strokeWidth=3).encode(x='Iteration:Q',y='Loss:Q',tooltip=['Iteration','Loss']).properties(height=220)
        st.altair_chart(graph_style(chart),use_container_width=True)
        st.caption('Repeated tuning against the displayed test set would compromise its use as an unbiased final evaluation.')
    else: st.caption('Run the experiment to see measured results; no performance figures are pre-filled.')
elif page == 'SQL experiment log':
    heading('SQL  /  reproducibility','Experiment history','The database stores results of the digit-classification experiment. The MRI template is not used to train that model.')
    if PUBLIC_DEMO:
        st.info('Experiment storage is disabled in the public demo. Run the model to see results in the current session; results are not saved.')
    else:
        rows=history()
        if rows: st.dataframe(pd.DataFrame(rows,columns=['Run','UTC timestamp','Dataset','Model','Seed','Train','Test','Accuracy','Macro F1']),hide_index=True,use_container_width=True)
        else: st.info('No recorded experiments yet. Run the digit model first.')
    st.code('SELECT id, created_at, dataset, model, seed,\n       train_size, test_size, accuracy, macro_f1\nFROM experiments\nORDER BY id DESC;',language='sql')
    st.caption('Example query. Saving and the SQLite ledger are disabled online.' if PUBLIC_DEMO else 'Stored locally in SQLite: run metadata, aggregate metrics and confusion matrix. No images or individual predictions are saved.')
else:
    heading('Research notes  /  boundaries','What this prototype can and cannot show','The MNI152 viewer illustrates neuroimaging and image processing. A clinical research project requires distinct data, validation and governance.')
    st.markdown('''### MRI reference
The [Nilearn MNI152 template](https://nilearn.github.io/stable/modules/generated/nilearn.datasets.load_mni152_template.html) is a skull-stripped T1 anatomical reference. It is not a longitudinal dataset or an individual patient examination.
### Before an OASIS study
Review [OASIS access and data-use terms](https://sites.wustl.edu/oasisbrains/request-access/), obtain authorization and use secure storage. Do not publish restricted data.
### Avoid leakage
Define the cohort, outcome and prediction time first. Split by participant, keeping every visit and slice together. Fit preprocessing only on training data and exclude information from after the prediction time.
### Evaluate responsibly
Use participant-level validation and an untouched test set; quantify uncertainty and subgroup performance. No clinical validation, prognosis or diagnosis is supplied here.''')
