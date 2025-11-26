using AI_Library.Model.Engine;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Model.Layers
{
	public class Tanh : ILayer
	{
		public List<Value> Forward(List<Value> x)
		{
			return Functional.Tanh(x);
		}
		public List<Value> Parameters()
		{
			return new List<Value>();
		}
	}
}
