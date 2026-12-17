import os
import sys
import joblib
import numpy as np
import pandas as pd

_EXTRA_NOISE_SKILLS = {
    "civil engineering",
    "cash handling",
    "cnc programming",
    "retail experience",
}


def split_skills(text):
    if not text:
        return []
    return [t.strip() for t in str(text).split(',') if t.strip()]


class JobFamilyPredictor:
    def __init__(self, pkl_path):
        # 確保反序列化時無論當初從 __main__ 或其他模組儲存皆可找到 split_skills
        main_mod = sys.modules.get('__main__')
        if main_mod is not None and not hasattr(main_mod, 'split_skills'):
            setattr(main_mod, 'split_skills', split_skills)

        bundle = joblib.load(pkl_path)
        self.pipeline = bundle['pipeline']
        self.model_name = bundle['model_name']
        self.C = bundle['C']
        self.min_df = bundle['min_df']
        self.active_45_cols = bundle['active_45_cols']
        self.dropped_zero_cols = bundle.get('dropped_zero_cols', [])
        self.classes = list(bundle['classes'])

    def _build_input_df(self, selected_certs_stds, selected_skills):
        row = {'job_skills_pure': ', '.join(selected_skills or [])}
        selected_set = set(selected_certs_stds or [])
        for col in self.active_45_cols:
            row[col] = 1 if col in selected_set else 0
        return pd.DataFrame([row])[['job_skills_pure'] + self.active_45_cols]

    def predict(self, selected_certs_stds, selected_skills):
        df_in = self._build_input_df(selected_certs_stds, selected_skills)
        probas = self.pipeline.predict_proba(df_in)[0]
        pred_label = self.classes[int(probas.argmax())]

        ranked = sorted(
            [{'job_family': cls, 'probability': float(p)} for cls, p in zip(self.classes, probas)],
            key=lambda x: x['probability'],
            reverse=True
        )
        return {
            'top_job_family': pred_label,
            'rankings': ranked
        }

    def _get_mean_linear_coef(self):
        """萃取 CalibratedClassifierCV 各折 LinearSVC 的平均係數矩陣 (n_classes, n_features)。"""
        clf = self.pipeline.named_steps.get('clf') if hasattr(self.pipeline, 'named_steps') else self.pipeline.steps[-1][1]
        if not hasattr(clf, 'calibrated_classifiers_'):
            return None

        coefs = []
        for cc in clf.calibrated_classifiers_:
            est = getattr(cc, 'estimator', getattr(cc, 'base_estimator', None))
            if est is not None and hasattr(est, 'coef_'):
                coefs.append(np.asarray(est.coef_, dtype=float))
        if not coefs:
            return None
        return np.mean(coefs, axis=0)

    @staticmethod
    def _format_raw_feature_name(raw_feat: str) -> str:
        s = str(raw_feat)
        if s.startswith('skills__'):
            return s[len('skills__'):]
        if s.startswith('certs_stds__'):
            return s[len('certs_stds__'):]
        return s

    def explain_prediction(
        self,
        selected_certs_stds,
        selected_skills,
        top_family=None,
        top_k=5,
        what_if_n=3,
    ):
        """
        計算個人化局部歸因 (w_i * x_i) 與 Top-3 未勾選高權重缺口的 What-if 機率試算。
        不依賴 Streamlit，回傳純 Python 字典。
        """
        pred_out = self.predict(selected_certs_stds, selected_skills)
        rankings = pred_out['rankings']
        base_prob_map = {r['job_family']: float(r['probability']) for r in rankings}

        target_fam = top_family if top_family in self.classes else pred_out['top_job_family']
        cls_idx = self.classes.index(target_fam)
        base_prob = base_prob_map.get(target_fam, 0.0)

        mean_coef = self._get_mean_linear_coef()
        pre = self.pipeline.named_steps.get('pre') if hasattr(self.pipeline, 'named_steps') else self.pipeline[:-1]
        df_in = self._build_input_df(selected_certs_stds, selected_skills)

        if mean_coef is None or pre is None or not hasattr(pre, 'get_feature_names_out'):
            return {
                'target_family': target_fam,
                'base_probability': base_prob,
                'positive_drivers': [],
                'negative_drivers': [],
                'what_if_scenarios': [],
            }

        x_mat = pre.transform(df_in)
        x_vec = x_mat.toarray()[0] if hasattr(x_mat, 'toarray') else np.asarray(x_mat)[0]
        x_vec = np.asarray(x_vec, dtype=float)
        w_vec = mean_coef[cls_idx]
        feat_names = [str(f) for f in pre.get_feature_names_out()]

        contrib = w_vec * x_vec
        active_items = []
        for idx_f, val_c in enumerate(contrib):
            if abs(x_vec[idx_f]) < 1e-12 or abs(val_c) < 1e-6:
                continue
            disp = self._format_raw_feature_name(feat_names[idx_f])
            if disp.lower() in _EXTRA_NOISE_SKILLS:
                continue
            active_items.append({
                'feature': feat_names[idx_f],
                'display_name': disp,
                'weight': float(w_vec[idx_f]),
                'value': float(x_vec[idx_f]),
                'contribution': float(val_c),
            })

        positive_drivers = sorted(
            [it for it in active_items if it['contribution'] > 0],
            key=lambda it: it['contribution'],
            reverse=True,
        )[:top_k]

        negative_drivers = sorted(
            [it for it in active_items if it['contribution'] < 0],
            key=lambda it: it['contribution'],
        )[:top_k]

        # 篩選尚未勾選且權重為正的候選缺口做 What-if 試算
        sel_certs_set = set(selected_certs_stds or [])
        sel_skills_lower = {str(s).strip().lower() for s in (selected_skills or [])}

        candidate_indices = np.argsort(-w_vec)
        what_if_candidates = []
        seen_labels = set()

        for idx_f in candidate_indices:
            w_val = float(w_vec[idx_f])
            if w_val <= 0 or x_vec[idx_f] > 1e-9:
                continue
            raw_f = feat_names[idx_f]
            if raw_f.startswith('certs_stds__'):
                col_name = raw_f[len('certs_stds__'):]
                if col_name in sel_certs_set or col_name not in self.active_45_cols:
                    continue
                clean_lbl = re.sub(r'^(?:cert_|std_)', '', col_name)
                dedup_key = f"cert:{clean_lbl.lower()}"
                if dedup_key in seen_labels:
                    continue
                seen_labels.add(dedup_key)
                what_if_candidates.append({
                    'kind': 'cert',
                    'raw_value': col_name,
                    'display_name': clean_lbl,
                    'weight': w_val,
                })
            elif raw_f.startswith('skills__'):
                sk_name = raw_f[len('skills__'):].strip()
                sk_low = sk_name.lower()
                if sk_low in sel_skills_lower or sk_low in _EXTRA_NOISE_SKILLS:
                    continue
                # 避免多詞長句或過短雜訊干擾 What-if 展示
                if len(sk_name) > 42 or len(sk_low) < 2:
                    continue
                dedup_key = f"skill:{sk_low}"
                if dedup_key in seen_labels:
                    continue
                seen_labels.add(dedup_key)
                what_if_candidates.append({
                    'kind': 'skill',
                    'raw_value': sk_name,
                    'display_name': sk_name,
                    'weight': w_val,
                })

            if len(what_if_candidates) >= max(what_if_n * 3, 9):
                break

        what_if_scenarios = []
        for cand in what_if_candidates[:what_if_n]:
            sim_certs = list(selected_certs_stds or [])
            sim_skills = list(selected_skills or [])
            if cand['kind'] == 'cert':
                sim_certs.append(cand['raw_value'])
            else:
                sim_skills.append(cand['raw_value'])

            sim_out = self.predict(sim_certs, sim_skills)
            sim_prob_map = {r['job_family']: float(r['probability']) for r in sim_out['rankings']}
            new_prob = sim_prob_map.get(target_fam, base_prob)
            delta_pct = (new_prob - base_prob) * 100.0

            what_if_scenarios.append({
                'kind': cand['kind'],
                'display_name': cand['display_name'],
                'weight': cand['weight'],
                'base_prob_pct': base_prob * 100.0,
                'new_prob_pct': new_prob * 100.0,
                'delta_pct': delta_pct,
                'new_top_family': sim_out['top_job_family'],
            })

        return {
            'target_family': target_fam,
            'base_probability': base_prob,
            'positive_drivers': positive_drivers,
            'negative_drivers': negative_drivers,
            'what_if_scenarios': what_if_scenarios,
        }
