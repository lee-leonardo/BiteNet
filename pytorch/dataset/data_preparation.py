"""Polars port of ``dataset/data_preparation.py``.

The JSON each function writes is identical to the pandas version's (verified
in ``tests/test_data_preparation_parity.py``). Two deliberate differences:

* Every column is read as a string (``infer_schema=False`` / ``schema_overrides``
  with ``pl.String``). This is what the original achieves with
  ``dtype=object``: ICD-9 / NDC codes keep their leading zeros and dates stay
  ``YYYYMMDD`` text.
* Per-patient boolean masks over the whole frame (``df[df.ID == x]``) are
  replaced by a single ``partition_by(..., as_dict=True)`` per table, so the
  MIMIC-III path no longer re-scans every table for every admission.
"""

import glob
import json
import datetime

import polars as pl


cols = ['DESYNPUF_ID', 'CLM_ADMSN_DT', 'CLM_UTLZTN_DAY_CNT', 'CLM_DRG_CD',
        'ICD9_DGNS_CD_1', 'ICD9_DGNS_CD_2', 'ICD9_DGNS_CD_3', 'ICD9_DGNS_CD_4', 'ICD9_DGNS_CD_5',
        'ICD9_DGNS_CD_6', 'ICD9_DGNS_CD_7', 'ICD9_DGNS_CD_8', 'ICD9_DGNS_CD_9', 'ICD9_DGNS_CD_10',
        'ICD9_PRCDR_CD_1', 'ICD9_PRCDR_CD_2', 'ICD9_PRCDR_CD_3', 'ICD9_PRCDR_CD_4', 'ICD9_PRCDR_CD_5',
        'ICD9_PRCDR_CD_6']


def _not_null(value):
    """Replacement for the original's NaN self-comparison (``x == x``)."""
    return value is not None


def processing_cms(source_path, output_file):
    #     path ='../data/DESynPUF/inpatient' # use your path
    all_files = glob.glob(source_path + "/*.csv")
    # pandas: pd.read_csv(file_, dtype=object) -> keep everything as text
    frames = [pl.read_csv(file_, infer_schema=False) for file_ in all_files]
    frame = pl.concat(frames)
    data = frame.select(cols)
    unique_pats = data["DESYNPUF_ID"].unique(maintain_order=True).to_list()
    grouped = data.partition_by("DESYNPUF_ID", as_dict=True)

    patients = []
    for sub_id in unique_pats:
        patient = dict()
        patient['pid'] = sub_id
        visits = []
        acts = grouped[(sub_id,)]
        for row in acts.iter_rows(named=True):
            act = dict()
            admsn_dt = row['CLM_ADMSN_DT']
            day_cnt = row['CLM_UTLZTN_DAY_CNT']
            # skip if admision or discharge data is null
            if not _not_null(admsn_dt):
                continue
            act['admsn_dt'] = admsn_dt
            act['day_cnt'] = day_cnt
            DXs = []
            for i in range(10):
                dx = row['ICD9_DGNS_CD_' + str(i + 1)]
                # if dx is not null
                if _not_null(dx):
                    DXs.append(dx)
            act['DXs'] = DXs
            CPTs = []
            for i in range(6):
                cpt = row['ICD9_PRCDR_CD_' + str(i + 1)]
                # if cpt is not null
                if _not_null(cpt):
                    CPTs.append(cpt)
            act['CPTs'] = CPTs
            act['drg'] = row['CLM_DRG_CD']
            visits.append(act)
        patient['visits'] = visits
        patients.append(patient)

    with open(output_file, 'w') as outfile:
        json.dump(patients, outfile)

    print('done!!!!')

    return patients


def processing_mimic3(file_adm, file_dxx, file_txx, file_drug, file_drg, output_file):
    # pandas: dtype={'HOSPITAL_EXPIRE_FLAG': object} etc. -> keep codes / flags as text
    m_adm = pl.read_csv(file_adm, schema_overrides={'HOSPITAL_EXPIRE_FLAG': pl.String})
    m_dxx = pl.read_csv(file_dxx, schema_overrides={'ICD9_CODE': pl.String})
    m_txx = pl.read_csv(file_txx, schema_overrides={'ICD9_CODE': pl.String})
    m_drg = pl.read_csv(file_drg, schema_overrides={'DRG_CODE': pl.String})
    m_drug = pl.read_csv(file_drug, schema_overrides={'NDC': pl.String})

    # one pass per table instead of a full-frame filter per patient / admission
    adm_by_adm = m_adm.partition_by(['SUBJECT_ID', 'HADM_ID'], as_dict=True)
    dx_by_patient = m_dxx.partition_by('SUBJECT_ID', as_dict=True)
    dx_by_adm = m_dxx.partition_by(['SUBJECT_ID', 'HADM_ID'], as_dict=True)
    tx_by_adm = m_txx.partition_by(['SUBJECT_ID', 'HADM_ID'], as_dict=True)
    drug_by_adm = m_drug.partition_by(['SUBJECT_ID', 'HADM_ID'], as_dict=True)
    drg_by_adm = m_drg.partition_by(['SUBJECT_ID', 'HADM_ID'], as_dict=True)

    # get total unique patients (order of first appearance, as pandas .unique())
    unique_pats = m_dxx['SUBJECT_ID'].unique(maintain_order=True).to_list()

    patients = []  # store all preprocessed patients' data
    for sub_id in unique_pats:
        patient = dict()
        patient['pid'] = str(sub_id)
        pat_dxx = dx_by_patient[(sub_id,)]
        uni_hadm = pat_dxx['HADM_ID'].unique(maintain_order=True).to_list()  # all unique admissions
        visits = []
        for hadm in uni_hadm:
            act = dict()
            key = (sub_id, hadm)
            adm = adm_by_adm.get(key)
            if adm is None:
                raise KeyError('ADMISSIONS has no row for SUBJECT_ID=%s, HADM_ID=%s' % key)
            admsn_dt = datetime.datetime.strptime(adm['ADMITTIME'][0], "%Y-%m-%d %H:%M:%S")
            disch_dt = datetime.datetime.strptime(adm['DISCHTIME'][0], "%Y-%m-%d %H:%M:%S")
            death_flag = adm['HOSPITAL_EXPIRE_FLAG'][0]

            delta = disch_dt - admsn_dt
            act['admsn_dt'] = admsn_dt.strftime("%Y%m%d")
            act['day_cnt'] = str(delta.days + 1)

            codes = dx_by_adm[key]  # get all diagnosis codes in the adm
            DXs = []
            for dx in codes['ICD9_CODE']:
                # if dx is not null
                if _not_null(dx):
                    DXs.append(dx)

            TXs = []
            tx_codes = tx_by_adm[key]['ICD9_CODE'] if key in tx_by_adm else []  # all procedure codes in the adm
            for code in tx_codes:
                if _not_null(code):
                    TXs.append(code)

            drugs = []
            drug_codes = drug_by_adm[key]['NDC'] if key in drug_by_adm else []  # all drug codes in the adm
            for code in drug_codes:
                if _not_null(code) and code != '0':
                    drugs.append(code)

            drgs = []
            drg_codes = drg_by_adm[key]['DRG_CODE'] if key in drg_by_adm else []  # all drg codes in the adm
            for code in drg_codes:
                if _not_null(code):
                    drgs.append(code)

            act['DXs'] = DXs
            act['CPTs'] = TXs
            act['DRGs'] = drgs
            act['Drugs'] = drugs
            act['Death'] = death_flag
            visits.append(act)
        print('patient {} is processed!'.format(sub_id))
        patient['visits'] = visits
        patients.append(patient)

    with open(output_file, 'w') as outfile:
        json.dump(patients, outfile)

    return patients


if __name__ == "__main__":

    mimic_flag = False

    if mimic_flag:
        file_adm = '../../dataset/mimic3/ADMISSIONS.csv'
        file_dxx = '../../dataset/mimic3/DIAGNOSES_ICD.csv'
        file_txx = '../../dataset/mimic3/PROCEDURES_ICD.csv'
        file_drug = '../../dataset/mimic3/PRESCRIPTIONS.csv'
        file_drg = '../../dataset/mimic3/DRGCODES.csv'

        output_file = '../../dataset/processed/patients_mimic3_full.json'

        processing_mimic3(file_adm, file_dxx, file_txx, file_drug, file_drg, output_file)

    else:
        files_path = '../../dataset/cms'
        output_file = '../../dataset/processed/patients_cms_full.json'
        processing_cms(files_path, output_file)
