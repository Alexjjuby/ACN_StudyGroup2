import mne

from params import SRC_SPACING, BEM_CONDUCTIVITY, BEM_ICO, SINGLE_LAYER_BEM_SUBJECTS, SINGLE_LAYER_CONDUCTIVITY, fnames
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report


if __name__ == "__main__":
    parser = setup_argparser(description="Set up BEM and source spaces for a given subject", subject=True)
    args = parser.parse_args()
    subject = args.subject


    # ------------------------------------------------------------------
    # Create anatomy report
    # ------------------------------------------------------------------
    report_path = fnames.anatomy_report(subject=subject)
    report = setup_report(report_path, title=f"Anatomy Report | {subject}")
    
    # ------------------------------------------------------------------
    # Setup boundary element model (BEM)
    # ------------------------------------------------------------------
    bem_file = fnames.bem_model(subject=subject)
    bem_sol_file = fnames.bem_sol(subject=subject)

    # create the subject's derivatives folder if it does not exist yet
    bem_file.parent.mkdir(parents=True, exist_ok=True)

    # Make bem model

    #single layer model
    if subject in SINGLE_LAYER_BEM_SUBJECTS:
        bem_model = mne.make_bem_model(subject, conductivity=SINGLE_LAYER_CONDUCTIVITY, subjects_dir=fnames.subjects_dir)
        bem_info = "Single-layer BEM model (inner skull), ico=4"

    else:
        #three-layer model
        
        bem_model = None

        for ico in BEM_ICO:
            try:
                bem_model = mne.make_bem_model(subject, ico=ico, conductivity=BEM_CONDUCTIVITY, subjects_dir=fnames.subjects_dir)
                break
            except RuntimeError as e:
                print(f"BEM model failed with ico={ico}: {e}")

        if bem_model is None:
            raise RuntimeError(f"Could not create a three-layer BEM model for {subject} with ico={BEM_ICO}")

        bem_info = f"Three-layer BEM model, ico={ico}"

    print(f"BEM model created: {bem_info}")
    report.add_html(f"<p>{bem_info}</p>", title="BEM model type", replace=True)
    # write bem surfaces to disk
    mne.write_bem_surfaces(bem_file, bem_model, overwrite=True)



    # Make bem solution
    bem_sol = mne.make_bem_solution(bem_model, verbose=None)
    # write bem surfaces to disk
    mne.write_bem_solution(bem_sol_file, bem_sol, overwrite=True)
   

   
    # Add to report
    report.add_bem(subject=subject,
    subjects_dir=fnames.subjects_dir,
    title=f"BEM model for {subject}",
    replace=True)
    # IDK if we can add the bem solution also? Did not seem possible in documentation //Daniel


    # ------------------------------------------------------------------
    # Set up source space(s). Atleast surface source space, but you can also add volume + combined
    # ------------------------------------------------------------------
    # Set up surface source space
    src_surf = mne.setup_source_space(
    subject, 
    spacing=SRC_SPACING,
    subjects_dir=fnames.subjects_dir,
    add_dist=False # distances between sources are not needed, and very slow to compute
    )

    # write to disk
    mne.write_source_spaces(fnames.src_surface(subject=subject, surf_spacing=SRC_SPACING), src_surf, overwrite=True)


    # TODO: Maybe create volume + combined source spaces?
    # Skipping this one for now, don't think we need it //Daniel



    # ------------------------------------------------------------------
    # Compute morphs to fsaverage and save
    # ------------------------------------------------------------------
    subject_to = "fsaverage"

    # Create the morph using mne.compute_source_morph
    # morph to the fsaverage cortical surface, so we can use the fsaverage labels in 07
    morph = mne.compute_source_morph(
    src_surf,
    subject_from=subject,
    subject_to=subject_to,
    subjects_dir=fnames.subjects_dir,
    verbose=False,
    )

    # Save the morph
    morph.save(fnames.src_morph(subject=subject), overwrite=True)
    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    save_report(report, report_path)
