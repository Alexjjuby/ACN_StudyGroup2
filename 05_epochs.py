
import mne

from params import fnames, EVENTS_MIN_DURATION, EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE, L_FREQ, H_FREQ, FILT_METHOD, ICA_L_FREQ, ICA_METHOD, EVENT_ID, PHOTODIODE_CH_NAME
from utils.update_event import update_event_id
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from utils.photodiode import adjust_timing_of_events_photodiode

if __name__ == "__main__":
    parser = setup_argparser(description="Epoch the data", subject=True)
    args = parser.parse_args()
    subject = args.subject

    # ------------------------------------------------------------------
    # Open preprocessing report
    # ------------------------------------------------------------------
    report_path = fnames.preproc_report(subject=subject)
    report = setup_report(report_path, title=f"Preprocessing Report | {subject} ")

    # ------------------------------------------------------------------
    # Load the ICA preprocessed data
    # ------------------------------------------------------------------
    # TODO: Use fnames to define the filepath ########################## L_FREQ_ICA or L_FREQ here? I got error with L-FREQ //Daniel
    processed_ica_path = fnames.sub_filtered_ica(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)

    # TODO: Load the data
    processed_ica = mne.io.read_raw_fif(processed_ica_path, preload=True)

    # ------------------------------------------------------------------
    # Now you've had some practise working this way! 
    # Try to create headings yourself and add relevant code!
    # What steps need to be done? 
    # Which things can we visualise on the way to make sure everything looks good? 
    # hint hint hints: 
    #   https://mne.tools/stable/generated/mne.Report.html#mne.Report.add_events
    #   https://mne.tools/stable/generated/mne.Report.html#mne.Report.add_epochs
    # maybe also take a look at the photodiode notebook?
    # ------------------------------------------------------------------
   

    # ------------------------------------------------------------------
    # Find the events
    # ------------------------------------------------------------------
    events = mne.find_events(processed_ica, min_duration=EVENTS_MIN_DURATION)
    
    #adjust trigger timing in code
    if subject == "0188":
        adjusted_events = events.copy()
        adjusted_events[:, 0] = adjusted_events[:, 0] + 36
    
    else:
        adjusted_events = adjust_timing_of_events_photodiode(
            processed_ica, events, EVENT_ID,
            report=report, photodiode_ch_name=PHOTODIODE_CH_NAME,
            stim_trigs=[1, 3]
        )


    # Call the updating event function from the utils folder
    event_id = update_event_id(adjusted_events)

    # ------------------------------------------------------------------
    # Plot 
    # ------------------------------------------------------------------
    mne.viz.plot_events(adjusted_events, event_id=event_id, first_samp=processed_ica.first_samp)


    # ------------------------------------------------------------------
    #Creating Epochs 
    # ------------------------------------------------------------------
    epochs = mne.Epochs(
        processed_ica, 
        events = adjusted_events, 
        event_id = event_id, 
        tmin = EPOCHS_TMIN, 
        tmax = EPOCHS_TMAX,  
        baseline = BASELINE, 
        reject = None,
        preload = True
        )

    epochs.resample(DOWNSAMPLE_RATE)


    # ------------------------------------------------------------------
    # Save epochs. Remember to include relevant parameters in file name
    # ------------------------------------------------------------------
    epoch_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    epochs.save(epoch_path, overwrite=True)


    # ------------------------------------------------------------------
    # Add to report
    # ------------------------------------------------------------------
    
    # Adding events to the report
    report.add_events(
        adjusted_events, 
        title=f"Corresponding Events",
        sfreq=1000,
        event_id = event_id,
        replace=True
        )

    # Adding epochs to the report
    report.add_epochs(
        epochs, 
        title=f"Epochs",
        psd=True, 
        replace=True
        )


    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    save_report(report, report_path)