import unittest
from opd.config import load,resolve


class RecipeTests(unittest.TestCase):
    def test_all_registered_recipes_resolve_and_keep_formal_profile(self):
        for name in load('experiments.json')['experiments']:
            full = resolve(name)
            short = resolve(name, smoke=True, steps=2)
            self.assertEqual(short['formal_protocol'],full['formal_protocol'])
            self.assertEqual(short['steps'],2)
            self.assertEqual(full['batch']%full['mini_batch'],0)
            self.assertEqual(full['step_unit'],'trainer_global_step')
            self.assertIn(full['domain'],['math','code','if','tool'])
    def test_each_cross_domain_has_both_teacher_identities(self):
        for domain in ['code','if','tool']:
            a,b=resolve(domain+'-default'),resolve(domain+'-strong')
            self.assertNotEqual(a['teacher'],b['teacher'])
            for key in ['student','batch','mini_batch','rollout_n','prompt_tokens','response_tokens','seed']:
                self.assertEqual(a[key],b[key])
    def test_step_and_probe_overrides_are_validated(self):
        for args in (
            {'steps': 1},
            {'objective': 'unknown_obj'},
            {'teacher_temperature': 0.0},
            {'teacher_temperature': -1.0},
            {'objective': 'full_vocabulary', 'teacher_temperature': 1.2},
            {'save_frequency': 0},
            {'probe': {'ratio': 1.5}},
            {'probe': {'match': 'top_mag'}},
            {'probe': {'eligible': 'invalid'}},
            {'probe': {'rank_by': 'student'}},
            {'probe': {'magnitude_scale': 0.4}},
            {'probe': {'magnitude_operation': 'equalize', 'magnitude_scale': 0.0}},
            {'probe': {'preset': 'top20-mask'}},
            {'probe': {'preset': 'top20-rl-shift-mask'}},
            {'objective': 'full_vocabulary', 'probe': {}},
            {'objective': 'student_topk16', 'probe': {'sign_operation': 'pos_only', 'selection': 'top_mag'}},
            {'objective': 'student_topk16', 'probe': {'sign_operation': 'pos_only', 'magnitude_operation': 'equalize'}},
            {'objective': 'student_topk16', 'base_policy': 'reasoning_student'},
        ):
            with self.assertRaises(ValueError, msg=str(args)):
                resolve('math-justrl', **args)

    def test_probe_presets_and_global_metadata_are_clean(self):
        fixed = resolve('math-justrl', probe={'preset': 'fixed-magnitude', 'magnitude_scale': 0.4})
        self.assertEqual(fixed['probe']['sign_operation'], 'keep')
        self.assertEqual(fixed['probe']['magnitude_operation'], 'equalize')
        self.assertEqual(fixed['probe']['magnitude_scale'], 0.4)
        self.assertIsNone(fixed['probe']['selection'])
        self.assertIsNone(fixed['probe']['ratio'])

        topk_fixed = resolve('math-sign-swap', objective='student_topk16',
                             probe={'preset': 'fixed-magnitude', 'magnitude_scale': 0.8})
        self.assertEqual(topk_fixed['probe']['sign_operation'], 'keep')
        self.assertEqual(topk_fixed['probe']['magnitude_operation'], 'equalize')
        self.assertEqual(topk_fixed['probe']['magnitude_scale'], 0.8)

        topk_pos = resolve('math-sign-swap', objective='student_topk16', probe={'preset': 'pos-only'})
        self.assertEqual(topk_pos['probe']['sign_operation'], 'pos_only')
        self.assertIsNone(topk_pos['probe']['selection'])
        self.assertIsNone(topk_pos['probe']['ratio'])

        masked = resolve('math-7b', probe={'preset': 'top20-mask'})
        self.assertEqual((masked['teacher'], masked['second_teacher']), ('strong_teacher', 'math_teacher'))
        self.assertEqual(masked['probe']['eligible'], 'disagreement')
        self.assertEqual(masked['probe']['sign_operation'], 'mask')
        self.assertEqual(masked['probe']['magnitude_operation'], 'equalize')

        with self.assertRaisesRegex(ValueError, 'historical_shift'):
            resolve('math-7b-rl400', probe={'preset': 'top20-mask'})
        with self.assertRaisesRegex(ValueError, 'distinct reference_teacher and base_policy'):
            resolve('math-7b-rl400', base_policy='math_teacher_step400', probe={'preset': 'top20-rl-shift-mask'})

        for exp, expected_ref in (('code-strong', 'code_teacher'),
                                  ('if-strong', 'if_teacher'),
                                  ('tool-strong', 'tool_teacher')):
            cross = resolve(exp, probe={'preset': 'top20-mask', 'magnitude_operation': 'original'})
            self.assertEqual(cross['second_teacher'], expected_ref)

    def test_math_schedule_follows_estimator(self):
        for experiment in ('math-7b', 'math-justrl'):
            for objective in ('student_topk16', 'full_vocabulary', 'sampled_token_k1', 'student_topk64'):
                plan = resolve(experiment, objective=objective)
                expected = (64, 1) if objective in ('student_topk16', 'full_vocabulary') else (16, 4)
                self.assertEqual((plan['mini_batch'], plan['actor_updates_per_trainer_step']), expected)

    def test_cross_domain_probe_magnitudes(self):
        for domain in ('if', 'code', 'tool'):
            for preset in ('top20-mask', 'random20-mask', 'top20-replace', 'random20-replace',
                           'top20-flip-rest', 'random20-flip-rest'):
                experiment = domain + ('-default' if 'flip' in preset else '-strong')
                plan = resolve(experiment, probe={'preset': preset})
                expected = 'equalize' if domain == 'tool' else 'original'
                self.assertEqual(plan['probe']['magnitude_operation'], expected)
                override = resolve(experiment, probe={'preset': preset, 'magnitude_operation': 'equalize'})
                self.assertEqual(override['probe']['magnitude_operation'], 'equalize')

    def test_probe_transform_and_cli_share_cross_domain_defaults(self):
        from opd.probe import ProbeSpec

        for domain in ('code', 'if'):
            for override in ({}, {'magnitude_operation': 'equalize'}, {'magnitude_scale': 0.4}):
                params = {'preset': 'top20-mask', **override}
                direct = resolve(domain + '-strong', probe=params)
                via_transform = resolve(domain + '-strong', observer_teacher=domain + '_teacher',
                                        transform={'name': 'probe', 'params': params})
                spec = ProbeSpec.from_dict(via_transform['transform']['params'])
                self.assertEqual(spec.magnitude_operation, direct['probe']['magnitude_operation'])
                self.assertEqual(spec.magnitude_scale, direct['probe']['magnitude_scale'])
                self.assertEqual(params, {'preset': 'top20-mask', **override})

    def test_rl_shift_checkpoints(self):
        models = load('assets.json')['models']
        revisions = set()
        for step in (400, 1000, 1200, 1400, 1600, 1800, 2000, 3000, 4200):
            with self.subTest(step=step):
                key = f'math_teacher_step{step}'
                model = models[key]
                self.assertEqual(model['repo'], 'hbx/JustRL-DeepSeek-1.5B')
                self.assertEqual(model['directory'], f'JustRL-DeepSeek-1.5B-step{step}')
                self.assertRegex(model['revision'], r'^[0-9a-f]{40}$')
                self.assertNotIn(model['revision'], revisions)
                revisions.add(model['revision'])
                plan = resolve(f'math-7b-rl{step}', probe={'preset': 'top20-rl-shift-mask'})
                self.assertEqual(plan['student'], key)
                self.assertEqual(plan['teacher'], 'strong_teacher')
                self.assertEqual(plan['second_teacher'], key)
                self.assertEqual(plan['base_policy'], 'reasoning_student')
                self.assertEqual(plan['probe']['rank_by'], 'historical_shift')

    def test_paper_scope_and_objective_resolution(self):
        models = load('assets.json')['models']
        self.assertEqual(models['math_teacher_step200']['repo'], 'hbx/JustRL-DeepSeek-1.5B')
        training = load('assets.json')['training']
        self.assertEqual(set(training), {'math', 'code', 'if', 'tool'})
        self.assertEqual((training['math']['repo'], training['math']['expected_rows']), ('thunlp/OPD', 17917))
        self.assertEqual((training['code']['repo'], training['code']['split']), ('open-r1/codeforces', 'train'))
        self.assertEqual((training['if']['repo'], training['if']['split']), ('openbmb/UltraData-SFT-2605', 'no_think'))
        self.assertEqual((training['tool']['repo'], training['tool']['split']), ('Salesforce/xlam-function-calling-60k', 'train'))
        self.assertEqual(resolve('code-default')['importance_threshold'], 5)
        self.assertIsNone(resolve('math-justrl')['importance_threshold'])
        self.assertEqual(resolve('math-7b')['coefficient_sources']['sign_model'], 'strong_teacher')
        for objective in ('sampled_token_k1', 'student_topk16', 'full_vocabulary'):
            plan = resolve('math-sign-swap', objective=objective,
                           sign_teacher='math_teacher', magnitude_teacher='strong_teacher')
            self.assertEqual(plan['coefficient_sources'],
                             {'sign_model': 'math_teacher', 'magnitude_model': 'strong_teacher'})
            self.assertEqual((plan['steps'], plan['batch'], plan['rollout_n']), (200, 64, 4))
            self.assertEqual((plan['mini_batch'], plan['actor_updates_per_trainer_step']), (64, 1))
        grad = resolve('math-sign-swap', objective='sampled_token_k1', observe_gradients=4096,
                       sign_teacher='math_teacher', magnitude_teacher='strong_teacher')
        self.assertEqual((grad['mini_batch'], grad['actor_updates_per_trainer_step']), (16, 4))
        self.assertFalse(grad['dynamic_batch'])
        self.assertEqual(resolve('math-justrl')['actor_updates_per_trainer_step'], 4)
        temp = resolve('math-sign-swap', objective='student_topk16', teacher_temperature=1.2, save_frequency=20)
        self.assertEqual(temp['teacher_temperature'], 1.2)
        self.assertEqual(temp['save_frequency'], 20)
        for exp, teacher in (('if-olmo2-1b', 'olmo2_1b_teacher'),
                             ('if-olmo2-7b', 'olmo2_7b_teacher'),
                             ('if-olmo2-13b', 'olmo2_13b_teacher')):
            olmo = resolve(exp)
            self.assertEqual((olmo['student'], olmo['teacher'], olmo['domain']), ('olmo2_student', teacher, 'if'))
            self.assertEqual((olmo['rollout_context_tokens'], olmo['prompt_tokens'],
                              olmo['response_tokens']), (4096, 2048, 2047))
            self.assertEqual((olmo['steps'], olmo['batch'], olmo['rollout_n'],
                              olmo['actor_updates_per_trainer_step']), (300, 64, 1, 1))
        plan = resolve('math-7b', probe={'sign_operation': 'mask', 'eligible': 'disagreement'})
        self.assertEqual((plan['teacher'], plan['second_teacher']), ('strong_teacher', 'math_teacher'))

    def test_deepcoder_overlap_retains_the_paper_recipe(self):
        plan = resolve('math-deepcoder-top64')
        self.assertTrue(plan['observe_topk_overlap'])
        self.assertEqual((plan['top_k'], plan['seed'], plan['steps'], plan['save_frequency']), (64, 42, 200, 20))
        self.assertEqual((plan['student'], plan['teacher']), ('strong_teacher', 'deepcoder_teacher'))
        self.assertEqual(plan['actor_updates_per_trainer_step'], 4)
        self.assertIsNone(plan['importance_threshold'])
        with self.assertRaises(ValueError):
            resolve('math-deepcoder-top64', objective='sampled_token_k1')


if __name__ == '__main__':
    unittest.main()
