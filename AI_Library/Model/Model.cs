using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Model
{
	public abstract class Model
	{
		public Model()
		{
			layers = new List<ILayer>();
		}
		public List<ILayer> layers;
		public abstract List<Value> Forward(List<Value> x);
		public List<Value> Parameters()
		{
			List<Value> output = new List<Value>();
			foreach (ILayer layer in layers) output.AddRange(layer.Parameters());
			return output;
		}
	}
}
