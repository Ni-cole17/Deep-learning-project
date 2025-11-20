import os
import wfdb


## Activate venv
# .\venv\Scripts\activate

DATA_DIR = 'ic1/mitb/'
os.makedirs(DATA_DIR, exist_ok=True)

records = ['100','101','102','103','104','105','106','107','108','109',
           '111','112','113','114','115','116','117','118','119',
           '121','122','123','124','200','201','202','203','205',
           '207','208','209','210','212','213','214','215','217',
           '219','220','221','222','223','228','230','231','232','233','234']

# Baixar (pode demorar). wfdb.rdsamp com remote True também funciona.
# Se já estiver, pule o download.
print("Baixando/checando registros MIT-BIH (se já existirem, serão reutilizados)...")
for r in records:
    local = os.path.join(DATA_DIR, r + '.dat')
    if not os.path.exists(local):
        try:
            wfdb.dl_database('mitdb', os.path.join(DATA_DIR, r), [r])
        except Exception as e:
            print(f"Erro ao baixar {r}: {e} (pular)")
