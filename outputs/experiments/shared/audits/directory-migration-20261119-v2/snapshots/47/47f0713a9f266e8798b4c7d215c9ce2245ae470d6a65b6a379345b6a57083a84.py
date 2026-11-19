import unittest
from copy import deepcopy

import numpy as np

from scripts.audit_cross_layer_round10 import (audit_model, independent_features, independent_counts,
                                               independent_ranking, independent_acceptance, selection_from_curves,
                                               compare_fields, audit_baseline_scores, audit_policy_candidates)
from src.cross_layer_reliability import cross_layer_features, fit_lr, pair_metrics, ranked_acceptance
from src.reliability_features import make_reliability_features
from src.reliability_model import fit_clean_models, predict_reliability


class AuditTests(unittest.TestCase):
    def test_nonfinite_saved_fields_fail_independent_audit(self):
        for value in (float('nan'),float('inf'),True,'0.1'):
            with self.assertRaises(ValueError):
                compare_fields({'risk':value},{'risk':.1},{'fields':0,'maximum_difference':0.})

    def test_independent_probabilities_and_js_reconstruct_raw_features(self):
        rng=np.random.default_rng(18)
        raw={key:rng.normal(size=(2,15,10)).astype(np.float32)
             for key in ('layer2_logits','layer3_logits','final_logits')}
        raw['pooled']=rng.normal(size=(2,15,512)).astype(np.float32)
        actual=independent_features(raw)
        expected=np.stack([cross_layer_features(raw['layer2_logits'][i],raw['layer3_logits'][i],
                                                raw['final_logits'][i],raw['pooled'][i]) for i in range(2)])
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)

    def test_baseline_audit_rejects_scores_disconnected_from_raw_logits(self):
        rng=np.random.default_rng(19)
        data={key:rng.normal(size=(2,25,10)).astype(np.float32)
              for key in ('layer2_logits','layer3_logits','final_logits')}
        data['pooled']=rng.normal(size=(2,25,512)).astype(np.float32)
        features=np.stack([make_reliability_features(data['final_logits'][view],data['pooled'][view])
                           for view in range(2)])
        bundle=fit_clean_models(features.reshape(-1,4),np.tile(np.arange(25)%2,2))
        data.update(formal_rm=np.stack([1-predict_reliability(bundle,x)['RM-Clean'] for x in features]),
                    MSP=1-features[:,:,0],Margin=-features[:,:,2],Entropy=features[:,:,1])
        counter={}
        audit_baseline_scores(data,bundle,counter)
        self.assertEqual(counter['baseline_score_values'],200)
        for name in ('formal_rm','MSP','Margin','Entropy'):
            changed=deepcopy(data)
            changed[name][0,0]+=.01
            with self.assertRaises(AssertionError):audit_baseline_scores(changed,bundle,{})

    def test_policy_selection_rejects_candidate_summary_detached_from_metrics(self):
        mean={'M':.04,'clean':{'risk':.01,'accepted_errors':9,'accepted':900},
              'augmented':{'risk':.07,'accepted_errors':63,'accepted':900}}
        metrics={'B1':mean,'B0':dict(mean,M=.05),
                 'formal_rm':{'M':.05,'clean':{'at_90':{'risk':.01}}}}
        candidate={'family':'B1','mean':deepcopy(mean),'M_delta_B0':-.01,'M_delta_formal':-.01,'eligible':True}
        counter={'fields':0,'maximum_difference':0.}
        self.assertEqual(audit_policy_candidates([candidate],metrics,{'B1'},counter),candidate)
        changed=deepcopy(candidate)
        changed['mean']['M']=.03
        with self.assertRaises(ValueError):audit_policy_candidates([changed],metrics,{'B1'},counter)
        changed=deepcopy(candidate)
        changed['M_delta_B0']=-.02
        with self.assertRaises(ValueError):audit_policy_candidates([changed],metrics,{'B1'},counter)
        with self.assertRaises(ValueError):audit_policy_candidates([candidate,candidate],metrics,{'B1'},counter)

    def test_explicit_copy_budget_and_rank_sum_have_same_tie_policy(self):
        ids=np.arange(7)
        score=np.array([0.,0.,.1,.3,.5,.8,.8])
        errors=np.array([0,1,0,0,1,0,1])
        counts=np.array([3,0,2,1,3,0,2])
        np.testing.assert_array_equal(independent_acceptance(ids,score,counts),ranked_acceptance(ids,score,counts))
        metrics=pair_metrics(ids,np.stack((errors,errors)),np.stack((score,score)))
        self.assertEqual(independent_counts(errors,independent_acceptance(ids,score))['accepted_errors'],
                         metrics['clean']['at_90']['accepted_errors'])
        ranking=independent_ranking(errors,score)
        self.assertAlmostEqual(ranking['error_auroc'],metrics['clean']['ranking']['error_auroc'])
        self.assertAlmostEqual(ranking['error_average_precision'],metrics['clean']['ranking']['error_average_precision'])

    def test_lr_gradient_and_scaler_audit_detect_unmatched_training_rows(self):
        rng=np.random.default_rng(9)
        x=rng.normal(size=(2,50,16))
        errors=(x[:,:,0]>0).astype(np.uint8)
        ids=np.arange(50)
        model=fit_lr(x,errors,ids,'B1')
        counter={'LR_fits':0,'MLP_models':0}
        audit_model(model,x,errors,ids,counter)
        self.assertEqual(counter['LR_fits'],1)
        with self.assertRaises(AssertionError):audit_model(model,x+1,errors,ids,counter)

    def test_epoch_selection_rejects_continuation_past_patience(self):
        held={'M':.1,'clean':{'at_90':{'risk':.02}}}
        baseline={'clean':{'at_90':{'risk':.02}}}
        rows=[{'epoch':i+1,'seeds':{str(seed):{'held':held} for seed in (42,142,242)},'eligible':True} for i in range(11)]
        selected,reason=selection_from_curves(rows,baseline)
        self.assertEqual(selected['epoch'],1)
        self.assertEqual(reason,'patience')
        rows.append({'epoch':12,'seeds':{str(seed):{'held':held} for seed in (42,142,242)},'eligible':True})
        with self.assertRaises(ValueError):selection_from_curves(rows,baseline)


if __name__=='__main__':unittest.main()
