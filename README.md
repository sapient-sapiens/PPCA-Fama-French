# PPCA Fama French

PPCA to the Fama–French 25 portfolios to learn latent risk factors and compare them against the traditional Fama–French 3-factor model.  
Out-of-sample performance plots show that the PPCA factors (n = 3) consistently achieve higher \(R^2\) than the standard factors across almost all portfolios.  
Correlation heatmaps indicate that the learned PPCA factors are related to the FF factors but appear as muddied and rotated signals. 

Data was taken from [the Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)

![Out-of-sample R² by portfolio](oos_r2_by_portfolio.png)

![PPCA vs Fama–French factor correlations](ppca_ff_correlations_heatmap.png)


