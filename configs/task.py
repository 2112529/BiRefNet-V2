import os


class ConfigTask:
    def __init__(self, base) -> None:
        self.task = ['DIS5K', 'COD', 'HRSOD', 'General', 'General-2K', 'Matting', 'PolypSeg'][0]
        self.testsets = {
            # Benchmarks
            'DIS5K': ','.join(['DIS-VD', 'DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4'][:]),
            'COD': ','.join(['CHAMELEON', 'NC4K', 'TE-CAMO', 'TE-COD10K']),
            'HRSOD': ','.join(['DAVIS-S', 'TE-HRSOD', 'TE-UHRSD', 'DUT-OMRON', 'TE-DUTS'][:]),
            # Practical use
            'General': ','.join(['DIS-VD', 'TE-P3M-500-NP']),
            'General-2K': ','.join(['DIS-VD', 'TE-P3M-500-NP']),
            'Matting': ','.join(['TE-P3M-500-P', 'TE-P3M-500-NP']),
            'PolypSeg': ','.join(['TE-Kvasir', 'TE-CVC-ClinicDB', 'TE-CVC-ColonDB', 'TE-CVC-300', 'TE-ETIS']),
        }[self.task]
        task_dir = os.path.join(base.data_root_dir, self.task)
        available_datasets = os.listdir(task_dir) if os.path.isdir(task_dir) else []
        testset_names = set(self.testsets.split(','))
        datasets_all = '+'.join(ds for ds in available_datasets if ds not in testset_names)
        self.training_set = {
            'DIS5K': ['DIS-TR', 'DIS-TR+DIS-TE1+DIS-TE2+DIS-TE3+DIS-TE4'][0],
            'COD': 'TR-COD10K+TR-CAMO',
            'HRSOD': ['TR-HRSOD+TR-UHRSD', 'TR-DUTS',
                      'TR-DUTS+TR-HRSOD', 'TR-DUTS+TR-HRSOD+TR-UHRSD', 'TR-DUTS+TR-UHRSD',
                      'TR-HRSOD', 'TR-UHRSD', 's3od'][0],
            'General': datasets_all,
            'General-2K': datasets_all,
            'Matting': 'TR-P3M-10K',
            'PolypSeg': 'TR-PolypSeg',
        }[self.task]
        # Training pairs from a list file (None = list each training_set dataset's im/ folder):
        # UTF-8, '#' lines are comments, one "im_rel<TAB>gt_rel[<TAB>im_w<TAB>im_h]" per line, paths relative to data_root_dir.
        self.train_list = None
