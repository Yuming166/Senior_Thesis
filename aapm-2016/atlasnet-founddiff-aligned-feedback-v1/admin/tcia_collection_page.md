Title: LDCT-AND-PROJECTION-DATA - The Cancer Imaging Archive (TCIA)

URL Source: https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/

Published Time: Tue, 17 Nov 2026 15:49:40 GMT

Markdown Content:
The Cancer Imaging Archive

## LDCT-and-Projection-data | Low Dose CT Image and Projection Data

Citation: [10.7937/9NPB-2637](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/#citations)|[26k Views](https://commons.datacite.org/doi.org/10.7937/9NPB-2637)|[68 Citations](https://commons.datacite.org/doi.org/10.7937/9NPB-2637)|[Dataset Index 34.2](https://scholardata.io/datasets/6905259)|[FAIR 85%](https://scholardata.io/datasets/6905259)| Image Collection

| Location | Species | Subjects | Data Types | Cancer Types | Size | External Resources | Status | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Head, Chest, and Abdomen | Human, Physical Phantom | 299 | CT, Demographic, Diagnosis, Measurement, Other, Protocol | Various | 1.29TB | Software/Source Code | Complete | 2026/11/09 |

[![Image 1](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-PD-logo.png)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-PD-logo.png)

Investigators at the Mayo Clinic, with funding from the National Institute of Biomedical Imaging and Bioengineering (EB 017095 and EB 017185), have built a library of CT patient projection data in an open and vendor-neutral format. This format, referred to as DICOM-CT-PD (_Additional information regarding the CT projection data format in the article by Chen et al at doi: [10.1118/1.4935406](https://doi.org/10.1118/1.4935406)_), is an extended DICOM format that contains CT projection data and acquisition geometry. The de-identified patient projection data in the library were decoded with help of the manufacturer and have been converted into an open standardized format.

Reconstructed images, patient age, and pathology annotation are also provided for these de-identified data sets. The library consists of scans from various exam types, including non-contrast head CT scans acquired for acute cognitive or motor deficit, low-dose non-contrast chest scans acquired to screen high-risk patients for pulmonary nodules, and contrast-enhanced CT scans of the abdomen acquired to look for metastatic liver lesions.

**2016 Low Dose CT Grand Challenge**

The 2016 Low Dose CT Grand Challenge, sponsored by the AAPM, NIBIB, and Mayo Clinic, used 30 contrast-enhanced abdominal CT patient scans, 10 for training and 20 for testing. Thirteen of the 20 testing datasets from the Grand Challenge were subsequently included in this larger collection of CT image and projection data (TCIA LDCT-and-Projection-data).Because of the frequency of requests received by Mayo and the AAPM for the complete 2016 Grand Challenge dataset, on September 21, 2021 all 30 cases were updated to use the same projection data format as used for the TCIA data library and made publicly available in a [single location](https://aapm.app.box.com/s/eaw4jddb53keg1bptavvvd1sf4x3pe9h).Please refer to the READ ME file at that location for a mapping between the case ID numbers used in the 2016 Grand Challenge and the case ID numbers used in the TCIA library for the 13 cases that exist in both libraries.

Additional information about the 2016 Low Dose CT Grand Challenge can be found on the[AAPM website](https://www.aapm.org/grandchallenge/lowdosect/)and in the[_Medical Physics_ paper](https://doi.org/10.1002/mp.12345)by McCollough et al.

### [Detailed Description](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/#)

For each patient CT scan, three types of data are provided: DICOM-CT-PD projection data, DICOM image data, and Excel clinical data reports. CT projection data are provided for both full and simulated lower dose levels and CT image data reconstructed using the commercial CT system are provided for the full dose projection data. For patients scanned on the SOMATOM Definition Flash CT scanner from Siemens Healthcare, CT image data reconstructed using the commercial CT system are also provided for the lower dose projection data. All CT images were reconstructed using a filtered back projection method. Several instructional documents are provided to help users extract needed information from the DICOM-CT-PD files, including a dictionary file for the DICOM-CT-PD format, a DICOM-CT-PD reader, and a user manual.

This collection comprises 99 head scans (labeled N for neuro), 100 chest scans (labeled C for chest), and 100 abdomen scans (labeled L for liver). Fifty cases for each scan type are from a SOMATOM Definition Flash CT scanner (Siemens Healthcare, Forchheim, Germany). Forty-nine head cases, 50 chest cases, and 50 abdomen cases are from a Lightspeed VCT CT scanner (GE Healthcare, Waukesha, WI). Together, these data will greatly facilitate the development and validation of new CT reconstruction and/or denoising algorithms, including those associated with machine learning or artificial intelligence.

### Acquisition protocol

All CT scans were acquired at routine dose levels for the practice at which they were obtained using standard-clinical protocols for the anatomical region of interest. Each clinical case was processed to include a second projection dataset at a simulated lower dose level. Head and abdomen cases are provided at 25% of the routine dose and chest cases are provided at 10% of the routine dose.

1 Additional information regarding the CT projection data format:Chen B, Duan X, Yu Z, Leng S, Yu L, McCollough CH. Technical Note: Development and validation of an open data format for CT projection data. Med Phys. 2015;42(12):6964. (doi: [https://doi.org/10.1118/1.4935406](https://doi.org/10.1118/1.4935406).)

## Data Access

Some data in this collection contains images that could potentially be used to reconstruct a human face. The process for requesting access to these is outlined in the [NIH Controlled Data Access Policy](https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/)page.

### Version 8: Updated 2026/11/09

Updates to the chest clinical data spreadsheet to correct 8 coordinates; the associated snapshots were unchanged. Updates to the manual to clarify that the viewing tool can affect how pixel coordinates are displayed. Removed.db files from the clinical data downloads as they were not useful.

| Title | Data Type | Format | Access Points | Subjects | Studies | Series | Images | License | Metadata |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images of the Chest | CT | DICOM | [Download (256.81gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20260520_Chest.tcia)[Search](https://portal.imaging.datacommons.cancer.gov/explore/filters/?BodyPartExamined=CHEST&collection_id=community&collection_id=ldct_and_projection_data) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 99 | 198 | 347 | 2,267,266 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20260520_Ches-nbia-digest-1.xlsx) |
| Images of the Liver | CT | DICOM | [Download (604.12gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20260520_Liver.tcia)[Search](https://portal.imaging.datacommons.cancer.gov/explore?shared_cart=LDCT-and-Projection-data_v07_20260520_Liver) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 100 | 200 | 350 | 5,759,639 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20260520_Phantom_Liver-nbia-digest.xlsx) |
| Images Phantom Object Only | CT | DICOM | [Download (1.8gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020.tcia)[Search](https://portal.imaging.datacommons.cancer.gov/explore/?shared_cart=LDCT-and-Projection-data-Phantom-April-6-2020) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 1 | 1 | 1 | 18,032 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020-nbia-digest.xlsx) |
| Images of the head (see Restricted License) | CT | DICOM | [Download (462.77gb)](https://www.cancerimagingarchive.net/wp-content/uploads/GC_manifest_LDCT-and-Projection-data_20260326.csv)[Search](https://general.datacommons.cancer.gov/#/data/%7B%22studies%22%3A%5B%22Low%20Dose%20CT%20Image%20and%20Projection%20Data%22%5D%2C%22upload%22%3A%5B%5D%2C%22autocomplete%22%3A%5B%5D%2C%22uploadMetadata%22%3A%7B%7D%7D) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 99 | 198 | 347 | 4,968,595 | [NIH Controlled Data Access Policy](https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20250814_Restricted-nbia-digest.xlsx) |
| DICOM-CT-PD User Manual | Other, Protocol | PDF | [Download (1.1mb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-Data_DICOM-CT-PD_User_Manual_v08_20261109.pdf) |  |  |  |  | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | — |
| Matlab DICOM-CTPD data dictionary | Other | TXT | [Download (25.62kb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Matlab DICOM-CTPD reader script | Other | MATLAB and ZIP | [Download (1.68kb)](https://www.cancerimagingarchive.net/wp-content/uploads/Matlab-DICOM-CTPD-reader-script.zip) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Clinical Data | Demographic, Diagnosis, Measurement | XLSX, ZIP, and JPG | [Download (108.7mb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-Data_Clinical_v08_20261109.zip) |  |  |  |  | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | — |

Related Datasets

Legend: Analysis Results| Collections

## External Resources

The following external resources have been made available by the data submitters. These are not hosted or supported by TCIA, but may be useful to researchers utilizing this collection.

*   The[Helix2Fan: Helical to fan-beam CT geometry rebinning and differentiable reconstruction of DICOM-CT-PD projections repository](https://github.com/faebstn96/helix2fan) on Github provides source code to load raw helical DICOM-CT-PD CT projections and rebin them to flat detector fan-beam geometry.

## Citations & Data Usage Policy

**Data Citation Required:** Users must abide by the [TCIA Data Usage Policy and Restrictions](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/). Attribution must include the following citation, including the Digital Object Identifier:

#### Data Citation
McCollough, C., Chen, B., Holmes III, D., Duan, X., Yu, Z., Yu, L., Leng, S., Fletcher, J. (2020). Low Dose CT Image and Projection Data (LDCT-and-Projection-data) (Version 8) [dataset]. The Cancer Imaging Archive. [https://doi.org/10.7937/9npb-2637](https://doi.org/10.7937/9npb-2637)

#### Acknowledgement
Presentations and publications shall acknowledge grants EB017095 and EB017185 (Cynthia McCollough, PI) from the National Institute of Biomedical Imaging and Bioengineering.

### [Acknowledgements](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/#)

This work would not have been possible without the support and efforts of many individuals and organizations.

*   A complete list of acknowledgements can be found [here](https://www.cancerimagingarchive.net/wp-content/uploads/Acknowledgements-Full-April-2020.docx).

### [Related Publications](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/#)

The authors recommended the following as the best source of additional information about this dataset:

#### Publication Citation
Moen, T. R., Chen, B., Holmes, D. R., III, Duan, X., Yu, Z., Yu, L., Leng, S., Fletcher, J. G., & McCollough, C. H. (2020). Low dose CT image and projection dataset. Medical Physics. [https://doi.org/10.1002/mp.14594](https://doi.org/10.1002/mp.14594)

No other publications were recommended by dataset authors.

## Research Community Publications

TCIA maintains a [list of publications](https://commons.datacite.org/doi.org/10.7937/9NPB-2637) that leveraged this dataset. If you have a manuscript you’d like to add please [contact TCIA’s Helpdesk](http://www.cancerimagingarchive.net/support/).

### [Previous Versions](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/#)

### Version 7: Updated 2025/08/14

Update July 2026: New Clinical data xlsx and jpg, and new User Manual pdf, supersedes previous files. No changes to DICOM.  
 —  
 Changed license for Chest and Liver patients from NIH Controlled Data Access (TCIA Restricted) to CC 4.0. There are 199 patients plus the Phantom object publicly accessible. There are 99 patients that are restricted as they contain images that could potentially be used to reconstruct a human face. After the initial release of this version, the manifest was split so Liver and Chest subjects could be downloaded separately.

| Title | Data Type | Format | Access Points | Subjects | Studies | Series | Images | License | Metadata |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images of the Chest | CT | DICOM | [Download (256.81gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20260520_Chest.tcia)[Search](https://portal.imaging.datacommons.cancer.gov/explore/filters/?BodyPartExamined=CHEST&collection_id=community&collection_id=ldct_and_projection_data) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 99 | 198 | 347 | 2,267,266 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20260520_Ches-nbia-digest-1.xlsx) |
| Images of the Liver | CT | DICOM | [Download (604.12gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20260520_Liver.tcia)[Search](https://portal.imaging.datacommons.cancer.gov/explore?shared_cart=LDCT-and-Projection-data_v07_20260520_Liver) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 100 | 200 | 350 | 5,759,639 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20260520_Liver-nbia-digest.xlsx) |
| Images Phantom Object Only | CT | DICOM | [Download (1.8gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020.tcia)[Search](https://portal.imaging.datacommons.cancer.gov/explore/?shared_cart=LDCT-and-Projection-data-Phantom-April-6-2020) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 1 | 1 | 1 | 18,032 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020-nbia-digest.xlsx) |
| Images of the head (see Restricted License) | CT | DICOM | [Download (462.77gb)](https://www.cancerimagingarchive.net/wp-content/uploads/GC_manifest_LDCT-and-Projection-data_20260326.csv)[Search](https://general.datacommons.cancer.gov/#/data/%7B%22studies%22%3A%5B%22Low%20Dose%20CT%20Image%20and%20Projection%20Data%22%5D%2C%22upload%22%3A%5B%5D%2C%22autocomplete%22%3A%5B%5D%2C%22uploadMetadata%22%3A%7B%7D%7D) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 99 | 198 | 347 | 4,968,595 | [NIH Controlled Data Access Policy](https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data_v07_20250814_Restricted-nbia-digest.xlsx) |
| DICOM-CT-PD User Manual | Other, Protocol | PDF | [Download (910kb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CTPD_User_Manual_Version4.pdf) |  |  |  |  | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | — |
| Matlab DICOM-CTPD data dictionary | Other | TXT | [Download (25.62kb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Matlab DICOM-CTPD reader script | Other | MATLAB and ZIP | [Download (1.68kb)](https://www.cancerimagingarchive.net/wp-content/uploads/Matlab-DICOM-CTPD-reader-script.zip) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Clinical Data | Demographic, Diagnosis, Measurement | XLSX, ZIP, and JPG | [Download (95mb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-Data_CR_HeadChestAbdomen_v4.zip) |  |  |  |  | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | — |

### Version 6: Updated 2023/04/03

Note the following corrections were made to the clinical data:

*   Lesion Z locations for all GE cases now reflect slice number

| Title | Data Type | Format | Access Points | Subjects | Studies | Series | Images | License | Metadata |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images | CT | DICOM | [Download (1.33tb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-March-2022.tcia)[Search](https://nbia.cancerimagingarchive.net/nbia-search/?MinNumberOfStudiesCriteria=1&CollectionCriteria=LDCT-and-Projection-data) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 299 | 597 | 1,045 | 13,013,532 | [NIH Controlled Data Access Policy](https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-March-2022-nbia-digest.xlsx) |
| Images Phantom Object Only | CT | DICOM | [Download (1.8gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020.tcia) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 1 | 1 | 1 | 18,032 | [NIH Controlled Data Access Policy](https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/) | [View](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020-nbia-digest.xlsx) |
| DICOM-CT-PD User Manual Version 3 | Other, Protocol | PDF | [Download (1.32mb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-User-Manual_Version-3.pdf) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Matlab DICOM-CTPD data dictionary | Other | TXT | [Download (25.62kb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Matlab DICOM-CTPD reader script | Other | MATLAB and ZIP | [Download (1.68kb)](https://www.cancerimagingarchive.net/wp-content/uploads/Matlab-DICOM-CTPD-reader-script.zip) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Clinical Data | Demographic, Diagnosis, Measurement | XLSX and ZIP | [Download (106.92kb)](https://www.cancerimagingarchive.net/wp-content/uploads/Clinical-data-Mar-2023.zip) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |

### Version 5: Updated 2022/12/15

Note: The following corrections were made to the clinical data:

*   Incorrect Lesion coordinates

    *   In some places the x/y coordinates for lesions was incorrect
    *   In almost all Siemens datasets, the Z axis was flipped

*   Incorrect UID

    *   Correction has been made to case L210 UID

| Title | Data Type | Format | Access Points | Subjects | Studies | Series | Images | License | Metadata |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images | CT | DICOM | [Download (1.33tb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-March-2022.tcia)[Search](https://nbia.cancerimagingarchive.net/nbia-search/?MinNumberOfStudiesCriteria=1&CollectionCriteria=LDCT-and-Projection-data) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 299 | 597 | 1,045 | 13,013,532 | [NIH Controlled Data Access Policy](https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/) | — |
| Images Phantom Object Only | CT | DICOM | [Download (1.8gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020.tcia) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 1 | 1 | 1 | 18,032 | [NIH Controlled Data Access Policy](https://www.cancerimagingarchive.net/nih-controlled-data-access-policy/) | — |
| DICOM-CT-PD User Manual Version 3 |  | PDF | [Download (1.32mb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-User-Manual_Version-3.pdf) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Matlab DICOM-CTPD data dictionary |  | TXT | [Download (25.62kb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Matlab DICOM-CTPD reader script |  | MATLAB and ZIP | [Download (5kb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-Data-v5-rad-4_reader-script_Nov2019.zip) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |
| Clinical Data |  | ZIP and CSV | [Download (393.64kb)](https://www.cancerimagingarchive.net/wp-content/uploads/Clinical-Reports-December-2022.zip) |  |  |  |  | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | — |

### Version 4: Updated 2022/03/31

Update on the GE data

The following corrections/changes have been made to the GE projection data:

*   The value in DICOM tag (0028,1052) RescaleIntercept has been re-calculated and updated.
*   DICOM tag(7033,1065) PhotonStatistics, which describes the incident x-ray beam profile after passing through the bowtie filter, has been added for every projection. The beam profile is characterized in terms of noise equivalent number of incident photons (i.e., noise equivalent quanta).. 
*   DICOM tag (0018,1151) XRayTubeCurrent has been updated for the chest and abdomen cases, which use tube current modulation. The value reflects the tube current for each projection view. With tube current modulation on, this value will vary across different project views. Tube current modulation is off for the head exams.
*   It was discovered that the projection data for chest case C197 was a duplication of case C009. Therefore, C197 has been omitted from the dataset,resulting in a total of 49 chest cases.
*   The projection data for the sequential head scans are contained in one directory for each dose level for each patient. DICOM tag (0020, 0012) Acquisition Number, which is a number identifying the single continuous gathering of data over a period of time (i.e., one scan), can be used to sort the data based on each sequential acquisition within the exam. A MATLAB code that will sort the data in this manner has been [provided here](https://www.cancerimagingarchive.net/wp-content/uploads/File_Sorter.zip).The .m files must be placed in the same directory containing the projection files to correctly identify and sort them. 

The previous version of the GE data has been replaced with the new data (Version 4); [click here](https://www.cancerimagingarchive.net/wp-content/uploads/GE_UIDs_TCIA-Mapping-Feb-11-2022.xlsx) to download a spreadsheet that maps the old UIDs to the new UIDs. You can access the updated series by [downloading this manifest](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-revised-GE-projection-March-2022.tcia). Please contact the TCIA Helpdesk at[help@cancerimagingarchive.net](mailto:help@cancerimagingarchive.net)with any questions.

| Title | Data Type | Format | Access Points | Subjects | Studies | Series | Images | License | Metadata |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images | CT | DICOM | [Download (1.33tb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-March-2022.tcia)[Search](https://nbia.cancerimagingarchive.net/nbia-search/?MinNumberOfStudiesCriteria=1&CollectionCriteria=LDCT-and-Projection-data) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 299 | 597 | 1,045 | 13,013,532 | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Images Phantom Object Only | CT | DICOM | [Download (1.8gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020.tcia) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 1 | 1 | 1 | 18,032 | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| DICOM-CT-PD User Manual Version 3 |  | PDF | [Download (1.32mb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-User-Manual_Version-3.pdf) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Matlab DICOM-CTPD data dictionary |  | TXT | [Download (25.62kb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Matlab DICOM-CTPD reader script |  | MATLAB and ZIP | [Download (1.76kb)](https://www.cancerimagingarchive.net/wp-content/uploads/ldct-and-projection-data-ver1-rad-4_Matlab.zip) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Clinical Data |  | ZIP and CSV | [Download (80.11mb)](https://www.cancerimagingarchive.net/wp-content/uploads/Clinical-reports-March-2022.zip) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |

### Version 3: Updated 2022/01/26

A fractional shift in pixel positions was identified between the full dose and low dose Siemens’ patient cases included in Version 1 and 2. In the DICOM tag called “image position patient”, the full dose positions are written with seven digits after the decimal while the low dose positions have only two digits after the decimal and, in some cases, there is an offset close to 0.5 mm. This occurred due to having the full dose (original) data reconstructed on the scanner at the time of the patient exam and the low dose data reconstructed at a later time (after noise was inserted in the projection data) using Siemens’ off-line reconstruction tools. Note that this shift is a consequence of a difference in the reconstruction tools used. **The projection data are not affected.** The shift primarily impacted those using the full dose and low dose images to train machine learning algorithms.

The Siemens image data have been reprocessed so that the pixel shift issue has been addressed. The DICOM tag “image patient position” is now identical for the full dose and low dose images. The previous version of the data has been replaced with the new data (Version 3); [click here](https://www.cancerimagingarchive.net/wp-content/uploads/Siemens_UIDs_TCIA-Mapping-Jan-21-2022.xlsx) to download a spreadsheet that maps the old UIDs to the new UIDs. You can access the updated series by [downloading](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-Pixel-Shift-data-300-series-Jan-2022.tcia)[this manifest](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-Pixel-Shift-data-300-series-Jan-2022.tcia).

| Title | Data Type | Format | Access Points | Subjects | Studies | Series | Images | License | Metadata |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images | CT | DICOM | [Download (1.02tb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-V3-Jan-2022.tcia)[Search](https://nbia.cancerimagingarchive.net/nbia-search/?MinNumberOfStudiesCriteria=1&CollectionCriteria=LDCT-and-Projection-data) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 151 | 301 | 601 | 10,115,379 | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Images Phantom Object Only | CT | DICOM | [Download (1.8gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020.tcia) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 1 | 1 | 1 | 18,032 | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| DICOM-CT-PD User Manual Version 3 |  | PDF | [Download (1.32mb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-User-Manual_Version-3.pdf) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Matlab DICOM-CTPD data dictionary |  | TXT | [Download (25.62kb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Matlab DICOM-CTPD reader script |  | MATLAB and ZIP | [Download (1.76kb)](https://wiki.cancerimagingarchive.net/download/attachments/52758026/DICOMCTPDreader%20Matlab%20DICOM-CTPD%20reader%20script.m?version=1&modificationDate=1573149470905&api=v2)[Download (1.76kb)](https://www.cancerimagingarchive.net/wp-content/uploads/ldct-and-projection-data-ver1-rad-4_Matlab.zip) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Clinical Data |  | ZIP and CSV | [Download (80.17mb)](https://www.cancerimagingarchive.net/wp-content/uploads/Clinical-Reports-V2.zip) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |

### Version 2: Updated 2020/08/11

Important information about the GE patient cases.

An incorrect value was found in the RescaleIntercept DICOM tag (0028,1052) in the GE data. Additionally, we have been asked by users to determine and add PhotonStatistics values to DICOM tag(7033,1065). Hence, access to the GE data (149 cases) has been temporarily suspended while we address these issues.

*   If you have already downloaded the GE data, you will want to download the updated data when it is again available.
*   The GE data are readily recognized, as they have only 3 series per patient case (Siemens data have 4).
*   The GE data can also be identified using the DICOM tag (0008,0070).
*   If you have already started a project with the GE data, please contact the Mayo team to discuss the issues in greater detail to discern if they impact your work. Please send your inquiry to[CTCIC@mayo.edu](mailto:CTCIC@mayo.edu)and the team will follow up with you.

| Title | Data Type | Format | Access Points | Subjects | Studies | Series | Images | License | Metadata |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images |  | DICOM | [Search](https://nbia.cancerimagingarchive.net/nbia-search/?MinNumberOfStudiesCriteria=1&CollectionCriteria=LDCT-and-Projection-data) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Images Phantom Object Only | CT | DICOM | [Download (1.8gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020.tcia) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 1 | 1 | 1 | 18,032 | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| DICOM-CT-PD User Manual Version 3 |  | PDF | [Download (1.32mb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-User-Manual_Version-3.pdf) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Matlab DICOM-CTPD data dictionary |  | TXT | [Download (25.62kb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Matlab DICOM-CTPD reader script |  | MATLAB and ZIP | [Download (1.76kb)](https://www.cancerimagingarchive.net/wp-content/uploads/ldct-and-projection-data-ver1-rad-4_Matlab.zip) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Clinical Data |  | ZIP and CSV | [Download (80.17mb)](https://www.cancerimagingarchive.net/wp-content/uploads/Clinical-Reports-V2.zip) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |

### Version 1: Updated 2020/04/22

| Title | Data Type | Format | Access Points | Subjects | Studies | Series | Images | License | Metadata |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Images |  | DICOM | [Search](https://nbia.cancerimagingarchive.net/nbia-search/?MinNumberOfStudiesCriteria=1&CollectionCriteria=LDCT-and-Projection-data) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Images Phantom Object Only | CT | DICOM | [Download (1.8gb)](https://www.cancerimagingarchive.net/wp-content/uploads/LDCT-and-Projection-data-Phantom-April-6-2020.tcia) Download requires [TCIA Data Retriever](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading+TCIA+Images) | 1 | 1 | 1 | 18,032 | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| DICOM-CT-PD User Manual Version 3 |  | PDF | [Download (1.32mb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-User-Manual_Version-3.pdf) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Matlab DICOM-CTPD data dictionary |  | TXT | [Download (25.62kb)](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-dict_v10-Matlab-DICOM-CTPD-data-dict.txt) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Matlab DICOM-CTPD reader script |  | MATLAB and ZIP | [Download (1.76kb)](https://www.cancerimagingarchive.net/wp-content/uploads/ldct-and-projection-data-ver1-rad-4_Matlab.zip) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
| Clinical Data |  | ZIP and CSV | [Download (80.17mb)](https://www.cancerimagingarchive.net/wp-content/uploads/Clinical-Reports-V2.zip) |  |  |  |  | [](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) | — |
