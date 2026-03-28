# preprocessing.py
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from .config import RAW_DIR, PROCESSED_DIR
from .logger import logger

FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]

# NSL-KDD includes an extra difficulty score column after the attack label
EXTRA_COLUMNS = ["label", "difficulty"]

ATTACK_TYPES = {
    'normal': 0,
    'neptune': 1, 'back': 1, 'land': 1, 'pod': 1, 'smurf': 1, 'teardrop': 1,
    'satan': 2, 'ipsweep': 2, 'nmap': 2, 'portsweep': 2, 'mscan': 2, 'saint': 2,
    'ftp_write': 3, 'guess_passwd': 3, 'imap': 3, 'multihop': 3, 'phf': 3, 'spy': 3,
    'warezclient': 3, 'warezmaster': 3, 'sendmail': 3, 'named': 3, 'snmpgetattack': 3, 'snmpguess': 3,
    'xlock': 3, 'xsnoop': 3, 'worm': 3, 'buffer_overflow': 3, 'loadmodule': 3,
    'perl': 3, 'rootkit': 3, 'httptunnel': 3, 'ps': 3, 'sqlattack': 3, 'udpstorm': 3,
    'mailbomb': 3, 'apache2': 3, 'processtable': 3, 'backdoor': 3,
}

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]


def load_nsl_kdd(file_path):
    logger.info(f"Loading NSL-KDD dataset from {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    columns = FEATURE_NAMES + EXTRA_COLUMNS
    df = pd.read_csv(file_path, names=columns)
    return df


def map_label(label):
    if isinstance(label, float) or isinstance(label, int):
        label = str(int(label))
    if isinstance(label, str):
        normalized = label.strip().lower()
        return ATTACK_TYPES.get(normalized, 3)
    return 3


def preprocess_data(df, scaler=None, encoder=None):
    df['label_class'] = df['label'].apply(map_label)
    y = df['label_class'].values
    X_num = df.drop(columns=['label', 'label_class', 'difficulty']).copy()

    if encoder is None:
        # sklearn 1.2+ uses sparse_output instead of sparse
        try:
            encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)
        encoded = encoder.fit_transform(X_num[CATEGORICAL_FEATURES])
    else:
        encoded = encoder.transform(X_num[CATEGORICAL_FEATURES])

    X_num = X_num.drop(columns=CATEGORICAL_FEATURES).values
    X_raw = np.hstack([X_num, encoded])

    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)
    else:
        X = scaler.transform(X_raw)

    return X.astype(np.float32), y, scaler, encoder


def save_processed(name, X, y):
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR, exist_ok=True)
    np.save(os.path.join(PROCESSED_DIR, f"{name}_X.npy"), X)
    np.save(os.path.join(PROCESSED_DIR, f"{name}_y.npy"), y)
    logger.info(f"Saved processed {name} data")


def build_train_test():
    train = load_nsl_kdd(os.path.join(RAW_DIR, "KDDTrain+.txt"))
    test = load_nsl_kdd(os.path.join(RAW_DIR, "KDDTest+.txt"))

    X_train, y_train, scaler, encoder = preprocess_data(train)
    X_test, y_test, _, _ = preprocess_data(test, scaler, encoder)

    save_processed("train", X_train, y_train)
    save_processed("test", X_test, y_test)
    return X_train, y_train, X_test, y_test


if __name__ == '__main__':
    build_train_test()
