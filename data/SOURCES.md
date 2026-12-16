# Calibration input sources

Quantities in the USDA tables are calendar-year thousand tonnes of milled rice. The 2008 column is the projection published in October 2008.

| Column | Source |
| --- | --- |
| imports_2007_kt, imports_2008_kt | [USDA ERS, Rice Outlook RCS-08j](https://downloads.usda.library.cornell.edu/usda-esmis/files/7s75dc36z/nv9355093/7m01bn91q/RCS-10-14-2008.pdf#page=27), October 14, 2008, Table 9. |
| exports_2007_kt | Same USDA report, Table 8. The CSV records the two exporters used in the eight-economy sensitivity analysis. Table 8 also reports 2007 exports of 200 kt for Japan and 161 kt for the Republic of Korea. Their imports in Table 9 were 700 and 265 kt. |
| fao_imports_2006_Mt | [FAO, Food Outlook](https://www.fao.org/4/j8126e/j8126e16.htm), December 2006, Table A7. |
| fao_imports_2007_Mt | [FAO, Food Outlook](https://www.fao.org/4/ah876e/ah876e14.htm), November 2007, Table A8. |
| utilization_2007_08_Mt | [FAO, Food Outlook](https://www.fao.org/4/ai474e/ai474e00.pdf), November 2008, Table A8. Singapore's input is set to its import volume. |
| apterr_earmark_kt | [ASEAN Plus Three Emergency Rice Reserve Agreement](https://aseanplusthree.asean.org/wp-content/uploads/2020/01/ASEAN-Plus-Three-Emergency-Rice-Reserve-Agreement-22.pdf#page=15), Attachment 1. |
| lat, lon | Capital-city coordinates stored in the calibration input, used for great-circle distance. |

The six baseline economies are Indonesia, Japan, the Republic of Korea, Malaysia, the Philippines and Singapore. They were identified as net importers using the October 2008 USDA tables. Countries without a separate entry in Table 9 are outside this table-based selection. The additional scenario includes China (1,340 kt exports, 472 kt imports) and Viet Nam (4,522 kt exports, 450 kt imports).

The monetary conversion uses the 2007 average Thai 100% B export price of US$335/t from the November 2008 FAO Food Outlook, Table A23. The calibration CSV contains selected values and constructed inputs. Source publications and any rights attached to them remain with their respective publishers.
