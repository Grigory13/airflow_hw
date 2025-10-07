import os
import dill
import json
import pandas as pd

from datetime import datetime

project_path = os.environ.get('PROJECT_PATH', '..')

def load_model(path):
    with open(path + max(os.listdir(path)), 'rb') as file:
        model = dill.load(file)

    return model

def load_json(path):
    dataframes = []

    for file_name in os.listdir(path):
        with open(f'{path}/{file_name}', 'r') as file:
            data = json.load(file)

        df = pd.DataFrame([data])
        dataframes.append(df)

    return pd.concat(dataframes, ignore_index=True)

def predict():
    model = load_model(path=f'{project_path}/data/models/')

    df = load_json(path=f'{project_path}/data/test/')

    y = model.predict(df)

    result_df = pd.DataFrame(y, columns=['prediction'])

    result_df.to_csv(f'{project_path}/data/predictions/preds_{datetime.now().strftime("%Y%m%d%H%M")}.csv', index=False)


if __name__ == '__main__':
    predict()
