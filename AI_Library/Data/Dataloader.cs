using AI_Library.Data.Datasets;
using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Utils;

namespace AI_Library.Data
{
	public class Dataloader
	{
		public Dataset dataset;
		private int batch_size;
		private int? random_state;
		private bool shuffle;
		public int Len;
		public int Count => Len;
		
		private List<List<List<Value>>> X;
		private List<List<Value>> y;

		public Dataloader(Dataset _dataset, int _batch_size, bool _shuffle = true, int? _random_state = null) 
		{
			random_state = _random_state;
			dataset = _dataset;
			shuffle = _shuffle;
			Len = dataset.Len / batch_size;
			X = new List<List<List<Value>>>(Len);
			y = new List<List<Value>>(Len);
			makeBatches();
		}
		private void makeBatches()
		{
			
			for (int i = 0; i < Len; i++) 
			{
				X.Add(dataset.X.GetRange(i, batch_size));
				y.Add(dataset.y.GetRange(i, batch_size));
			}
			if(shuffle)
			{
				RandomGen.Shuffle(X, y, random_state);
			}
		}
		public IEnumerator<(int, List<List<Value>>, List<Value>)> GetEnumerator()
		{
			for(int i = 0; i < Len; i++) yield return (i, X[i], y[i]);
		}
	}
}
